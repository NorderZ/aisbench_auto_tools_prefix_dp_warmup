import logging
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from cal_prefix_hit_rate import _fetch_metrics, _parse_labels, _SAMPLE
from rank_affinity import _pod_authority
from stable_window import stable_window


RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
PREEMPTIONS = "vllm:num_preemptions_total"
INTERVAL = 1.0


class RunningMetrics:
    def __init__(self, pods, model_name, recompute_counter=None, *, max_concurrency):
        self.pods = tuple(dict.fromkeys(_pod_authority(pod) for pod in (pods or ())))
        if not self.pods or not model_name:
            raise ValueError("--list-running 需要在 config.py 中配置 POD_INFO 和 MODEL_NAME")
        if recompute_counter and (
            not recompute_counter.endswith("_total")
            or recompute_counter in (PREEMPTIONS, "vllm:prompt_tokens_recomputed_total")
        ):
            raise ValueError("LIST_RUNNING_RECOMPUTE_COUNTER 必须是单独统计抢占后重算尝试的 counter")
        self.model_name = model_name
        self.max_concurrency = max_concurrency
        self.recompute_counter = recompute_counter
        self.names = (RUNNING, WAITING, PREEMPTIONS)
        if recompute_counter:
            self.names += (recompute_counter,)

    def _read_pod(self, pod):
        try:
            host, port = pod.rsplit(":", 1)
            return _parse_snapshot(_fetch_metrics(host, port, timeout=2), self.names, self.model_name)
        except Exception:
            # An unavailable scrape leaves an incomplete sample for this round.
            return {}

    def _snapshot(self, pool):
        per_pod = list(pool.map(self._read_pod, self.pods))
        return {
            name: {(pod, engine): value
                   for pod, samples in zip(self.pods, per_pod)
                   for engine, value in samples[name].items()}
            for name in self.names if all(samples.get(name) for samples in per_pod)
        }

    def measure(self, run_stage):
        shared_log = Path("aisbench.log")
        offset = shared_log.stat().st_size if shared_log.exists() else 0
        samples = []
        stop = Event()
        with ThreadPoolExecutor(max_workers=len(self.pods)) as pool:
            before = self._snapshot(pool)

            def poll():
                while not stop.is_set():
                    start = perf_counter()
                    snapshot = self._snapshot(pool)
                    samples.append((perf_counter(), snapshot))
                    stop.wait(max(0, INTERVAL - (perf_counter() - start)))

            worker = Thread(target=poll, name="engine-load-metrics")
            started = perf_counter()
            worker.start()
            try:
                stage_log = run_stage()
            finally:
                ended = perf_counter()
                stop.set()
                worker.join()
            after = self._snapshot(pool)

        samples = [(timestamp, snapshot) for timestamp, snapshot in samples if timestamp <= ended]
        window = None
        try:
            log_offset = offset if Path(stage_log) == shared_log else 0
            candidate = stable_window(stage_log, log_offset, self.max_concurrency)
            if started <= candidate[0] < candidate[1] <= ended:
                window = candidate
        except Exception:
            logging.debug("AISBench 稳态窗口不可用", exc_info=True)

        running, waiting, coverage = _averages(samples, window) if window else (None, None, 0)
        duration = f"{coverage:.1f}/{window[1] - window[0]:.1f}s" if window else "N/A"
        counters = [before, *(snapshot for _, snapshot in samples), after]
        preemptions = _counter_delta(counters, PREEMPTIONS)
        recomputes = _counter_delta(counters, self.recompute_counter)
        busy = any(any(before.get(name, {}).values()) for name in (RUNNING, WAITING))
        logging.info(
            "[P 侧合计] 稳态 running 平均=%s waiting 平均=%s 覆盖=%s 全量抢占=%s 全量重算=%s%s",
            "N/A" if running is None else f"{running:.2f}",
            "N/A" if waiting is None else f"{waiting:.2f}",
            duration,
            "N/A" if preemptions is None else preemptions,
            "N/A" if recomputes is None else recomputes,
            " 基线有在途" if busy else "",
        )
        return stage_log


def _parse_snapshot(text, names, model_name):
    values = {}
    duplicates = set()
    for line in text.splitlines():
        match = _SAMPLE.fullmatch(line)
        if not match or match[1] not in names:
            continue
        name, raw_labels, raw_value = match.groups()
        labels = _parse_labels(raw_labels)
        engine = labels.get("engine")
        if labels.get("model_name") != model_name or engine is None:
            continue
        number = Decimal(raw_value)
        if not number.is_finite() or number < 0 or number != number.to_integral_value():
            continue
        series = values.setdefault(name, {})
        if engine in series:
            duplicates.add(name)
        series[engine] = int(number)
    return {name: series for name, series in values.items() if name not in duplicates}


def _averages(samples, window):
    # Weight complete intervals whose starting readings are inside the client window.
    totals = {}
    expected_engines = None
    for index, (_, snapshot) in enumerate(samples):
        running, waiting = snapshot.get(RUNNING), snapshot.get(WAITING)
        if running and waiting and running.keys() == waiting.keys():
            if expected_engines is None:
                expected_engines = running.keys()
            if running.keys() == expected_engines:
                totals[index] = (sum(running.values()), sum(waiting.values()))
    spans = []
    for index, ((start, _), (end, _)) in enumerate(zip(samples, samples[1:])):
        if index not in totals or index + 1 not in totals:
            continue
        if window[0] <= start < window[1] and 0 < end - start <= 2 * INTERVAL:
            spans.append((min(end, window[1]) - start, *totals[index]))
    coverage = sum(dt for dt, _, _ in spans)
    if not coverage:
        return None, None, 0
    return (sum(dt * running for dt, running, _ in spans) / coverage,
            sum(dt * waiting for dt, _, waiting in spans) / coverage, coverage)


def _counter_delta(snapshots, name):
    if not name or any(name not in snapshot for snapshot in snapshots):
        return None
    first, *rest = [snapshot[name] for snapshot in snapshots]
    previous = first
    for current in rest:
        if current.keys() != previous.keys() or any(current[key] < previous[key] for key in current):
            return None
        previous = current
    return sum(previous[key] - count for key, count in first.items())
