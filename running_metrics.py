import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from math import ceil, floor
from pathlib import Path
from threading import Event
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
    def __init__(self, pods, model_name, recompute_counter=None, *, expected_dp=1, d_pods=None):
        self.pods = tuple(dict.fromkeys(_pod_authority(pod) for pod in (pods or ())))
        if not self.pods or not model_name:
            raise ValueError("--list-running 需要在 config.py 中配置 POD_INFO 和 MODEL_NAME")
        if recompute_counter and (
            not recompute_counter.endswith("_total")
            or recompute_counter in (PREEMPTIONS, "vllm:prompt_tokens_recomputed_total")
        ):
            raise ValueError("LIST_RUNNING_RECOMPUTE_COUNTER 必须是单独统计抢占后重算尝试的 counter")
        self.d_pods = ()
        self.d_error = None
        if d_pods:
            try:
                if not isinstance(d_pods, (list, tuple)):
                    raise ValueError("需要 host:port 列表")
                targets = tuple(_pod_authority(pod) for pod in d_pods)
                if len(set(targets)) != len(targets) or set(targets).intersection(self.pods):
                    raise ValueError("D 地址重复或与 POD_INFO 重叠")
                self.d_pods = targets
            except (TypeError, ValueError) as error:
                self.d_error = f"D_METRICS_PODS 配置无效：{error}"
        self.model_name = model_name
        self.expected_dp = expected_dp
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

    def _poll_pod(self, pod, started, stop):
        samples = {}
        tick = 0
        while not stop.wait(max(0, started + tick * INTERVAL - perf_counter())):
            snapshot = self._read_pod(pod)
            finished = perf_counter()
            samples[floor((finished - started) / INTERVAL)] = (finished, snapshot)
            # A slow endpoint skips missed ticks without delaying the other endpoints.
            tick = max(tick + 1, ceil((finished - started) / INTERVAL))
        return samples

    def measure(self, run_stage):
        shared_log = Path("aisbench.log")
        offset = shared_log.stat().st_size if shared_log.exists() else 0
        stop = Event()
        # One execution and one clock for both roles. Aggregate each role separately.
        targets = self.pods + self.d_pods
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            before = list(pool.map(self._read_pod, targets))
            started = perf_counter()
            workers = [pool.submit(self._poll_pod, pod, started, stop) for pod in targets]
            try:
                stage_log = run_stage()
            finally:
                ended = perf_counter()
                stop.set()
            per_pod = [worker.result() for worker in workers]
            after = list(pool.map(self._read_pod, targets))

        timing = None
        try:
            log_offset = offset if Path(stage_log) == shared_log else 0
            detail_path, window = request_window(stage_log, log_offset)
            if started <= window[0] < window[1] <= ended:
                timing = detail_path, window
        except Exception:
            logging.debug("请求时间窗不可用", exc_info=True)

        split = len(self.pods)
        self._report(self.pods, before[:split], per_pod[:split], after[:split], started, ended, timing)
        if self.d_pods:
            self._report(self.d_pods, before[split:], per_pod[split:], after[split:], started, ended, timing,
                         decode=True)
        elif self.d_error:
            logging.warning("[D侧·采样] DP 指标覆盖 N/A（%s）", self.d_error)
            for line in format_load_summary(None, None, None, None, label="D侧"):
                logging.info("%s", line)
        return stage_log

    def _report(self, pods, before, per_pod, after, started, ended, timing, *, decode=False):
        label = "D侧" if decode else "P侧或混部"
        before = _merge_snapshots(pods, before)
        after = _merge_snapshots(pods, after)
        samples = []
        last_tick = max((tick for pod_samples in per_pod for tick, (finished, _) in pod_samples.items()
                         if finished <= ended), default=-1)
        for tick in range(last_tick + 1):
            timestamp = started + tick * INTERVAL
            snapshots = []
            for pod_samples in per_pod:
                finished, snapshot = pod_samples.get(tick, (timestamp, {}))
                if finished <= ended:
                    timestamp = max(timestamp, finished)
                snapshots.append(snapshot if finished <= ended else {})
            samples.append((timestamp, _merge_snapshots(pods, snapshots)))

        counters = [before, *(snapshot for _, snapshot in samples), after]
        engines = {key for snapshot in counters for values in snapshot.values() for key in values}
        by_pod = Counter(pod for pod, _ in engines)
        # A D endpoint may expose many engines. Never assume the P rank count applies.
        observed = sum(max(1, by_pod[pod]) for pod in pods)
        expected_dp = observed if decode else max(self.expected_dp, observed)
        totals = _aggregate_samples(samples, engines, expected_dp)
        coverage = [available for _, _, available in totals]
        ramp = platform = first_active = None
        reason = "请求时间窗不可用"
        if timing:
            detail_path, window = timing
            coverage = [available for timestamp, _, available in totals if window[0] <= timestamp < window[1]]
            spans = _load_spans(totals, window)
            ramp, platform = load_phases(spans)
            if decode:
                first_active = next((s.start - window[0] for s in spans if s.running or s.waiting), None)
            reason = None if platform else "未观测到持续平台" if spans else "缺少完整引擎采样"
            try:
                _save_samples(detail_path, totals, window, expected_dp, decode=decode)
            except OSError:
                logging.warning("%s逐秒采样文件写入失败", label, exc_info=True)
        available = coverage[-1] if coverage else 0
        minimum = min(coverage, default=0)
        notes = []
        if decode:
            notes.append("按观测引擎" if len(by_pod) == len(pods) else "部分端点无数据，分母为下限")
        if minimum < available:
            notes.append(f"最低 {minimum}/{expected_dp}")
        complete = expected_dp in coverage
        if not complete:
            notes.append("未采齐")
        suffix = f"（{'，'.join(notes)}）" if notes else ""
        log_coverage = logging.info if complete else logging.warning
        if decode and not engines:
            log_coverage("[D侧·采样] DP 指标覆盖 N/A（未观测到目标模型的引擎）")
        else:
            log_coverage("[%s·采样] DP 指标覆盖 %d/%d%s", label, available, expected_dp, suffix)
        preemptions = _counter_delta(counters, PREEMPTIONS, engines, expected_dp)
        recomputes = _counter_delta(counters, self.recompute_counter, engines, expected_dp)
        busy = any(any(before.get(name, {}).values()) for name in (RUNNING, WAITING))
        ramp_line, platform_line = format_load_summary(
            ramp, platform, preemptions, recomputes, reason=reason, busy=busy, label=label)
        if decode and first_active is not None:
            ramp_line += f" 首次活跃=+{first_active:.1f}s"
            if platform:
                start = first_active + ramp.seconds
                platform_line += f" 平台区间=+{start:.1f}~{start + platform.seconds:.1f}s"
        logging.info("%s", ramp_line)
        logging.info("%s", platform_line)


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


def _merge_snapshots(pods, snapshots):
    merged = {}
    for pod, snapshot in zip(pods, snapshots):
        for metric, values in snapshot.items():
            merged.setdefault(metric, {}).update(((pod, engine), value) for engine, value in values.items())
    return merged


def _aggregate_samples(samples, engines, expected_dp):
    totals = []
    for timestamp, snapshot in samples:
        counts = None
        running, waiting = snapshot.get(RUNNING, {}), snapshot.get(WAITING, {})
        available = running.keys() & waiting.keys()
        if len(available) == expected_dp and available == engines:
            counts = (sum(running.values()), sum(waiting.values()))
        totals.append((timestamp, counts, len(available)))
    return totals


def _load_spans(totals, window):
    spans = []
    for (start, counts, _), (end, next_counts, _) in zip(totals, totals[1:]):
        if (counts is not None and next_counts is not None
                and window[0] <= start < window[1] and 0 < end - start <= 2 * INTERVAL):
            spans.append(LoadSpan(start, min(end, window[1]), *counts))
    return spans


def _save_samples(detail_path, totals, window, expected_dp, *, decode=False):
    path = detail_path.with_name("engine_load_samples_d.jsonl" if decode else "engine_load_samples.jsonl")
    with path.open("w", encoding="utf-8") as output:
        print(json.dumps({"drain_start_s": window[1] - window[0], "expected_dp": expected_dp}), file=output)
        for timestamp, counts, available in totals:
            running, waiting = counts if counts is not None else (None, None)
            print(json.dumps({
                "seconds": timestamp - window[0], "running": running, "waiting": waiting, "available_dp": available,
            }), file=output)


def _counter_delta(snapshots, name, engines, expected_dp):
    if not name or any(name not in snapshot for snapshot in snapshots):
        return None
    first, *rest = [snapshot[name] for snapshot in snapshots]
    if len(first) != expected_dp or first.keys() != engines:
        return None
    previous = first
    for current in rest:
        if current.keys() != previous.keys() or any(current[key] < previous[key] for key in current):
            return None
        previous = current
    return sum(previous[key] - count for key, count in first.items())
