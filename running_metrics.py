import json
import logging
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

from cal_prefix_hit_rate import _fetch_metrics, _parse_labels, _SAMPLE
from load_phases import LoadSpan, format_load_summary, load_phases
from rank_affinity import _pod_authority
from request_window import request_window


RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
PREEMPTIONS = "vllm:num_preemptions_total"
INTERVAL = 1.0


class RunningMetrics:
    def __init__(self, pods, model_name, recompute_counter=None):
        self.pods = tuple(dict.fromkeys(_pod_authority(pod) for pod in (pods or ())))
        if not self.pods or not model_name:
            raise ValueError("--list-running 需要在 config.py 中配置 POD_INFO 和 MODEL_NAME")
        if recompute_counter and (
            not recompute_counter.endswith("_total")
            or recompute_counter in (PREEMPTIONS, "vllm:prompt_tokens_recomputed_total")
        ):
            raise ValueError("LIST_RUNNING_RECOMPUTE_COUNTER 必须是单独统计抢占后重算尝试的 counter")
        self.model_name = model_name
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
        ramp = platform = None
        reason = "请求时间窗不可用"
        try:
            log_offset = offset if Path(stage_log) == shared_log else 0
            detail_path, window = request_window(stage_log, log_offset)
            if started <= window[0] < window[1] <= ended:
                totals = _aggregate_samples(samples)
                spans = _load_spans(totals, window)
                ramp, platform = load_phases(spans)
                reason = None if platform else "未观测到持续平台" if spans else "缺少有效引擎采样"
                _save_samples(detail_path, totals, window)
        except Exception:
            logging.debug("引擎爬坡或平台统计不可用", exc_info=True)
        counters = [before, *(snapshot for _, snapshot in samples), after]
        preemptions = _counter_delta(counters, PREEMPTIONS)
        recomputes = _counter_delta(counters, self.recompute_counter)
        busy = any(any(before.get(name, {}).values()) for name in (RUNNING, WAITING))
        for line in format_load_summary(ramp, platform, preemptions, recomputes, reason=reason, busy=busy):
            logging.info("%s", line)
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


def _aggregate_samples(samples):
    totals = []
    expected_engines = None
    for timestamp, snapshot in samples:
        counts = None
        running, waiting = snapshot.get(RUNNING), snapshot.get(WAITING)
        if running and waiting and running.keys() == waiting.keys():
            if expected_engines is None:
                expected_engines = running.keys()
            if running.keys() == expected_engines:
                counts = (sum(running.values()), sum(waiting.values()))
        totals.append((timestamp, counts))
    return totals


def _load_spans(totals, window):
    spans = []
    for (start, counts), (end, next_counts) in zip(totals, totals[1:]):
        if (counts is not None and next_counts is not None
                and window[0] <= start < window[1] and 0 < end - start <= 2 * INTERVAL):
            spans.append(LoadSpan(start, min(end, window[1]), *counts))
    return spans


def _save_samples(detail_path, totals, window):
    path = detail_path.with_name("engine_load_samples.jsonl")
    with path.open("w", encoding="utf-8") as output:
        print(json.dumps({"drain_start_s": window[1] - window[0]}), file=output)
        for timestamp, counts in totals:
            running, waiting = counts if counts is not None else (None, None)
            print(json.dumps({
                "seconds": timestamp - window[0], "running": running, "waiting": waiting,
            }), file=output)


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
