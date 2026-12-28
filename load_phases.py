import math
from statistics import median_low
from typing import NamedTuple, Optional


MIN_PLATFORM_SECONDS = 10


class LoadSpan(NamedTuple):
    start: float
    end: float
    running: int
    waiting: int


class PhaseStats(NamedTuple):
    seconds: Optional[float]
    running: Optional[float]
    waiting: Optional[float]
    waiting_peak: Optional[int]


def load_phases(spans):
    """Return ramp statistics and the highest sustained running platform."""
    best = None
    group_start = 0
    for index in range(1, len(spans) + 1):
        if index < len(spans) and spans[index - 1].end == spans[index].start:
            continue
        plateau = _highest_platform(spans, group_start, index)
        if plateau and (best is None or _score(spans, plateau) > _score(spans, best)):
            best = plateau
        group_start = index
    if best is None:
        return None, None

    start, end, _ = best
    first_active = next(index for index, span in enumerate(spans) if span.running or span.waiting)
    ramp_seconds = spans[start].start - spans[first_active].start
    ramp = _stats(spans[first_active:start], ramp_seconds)
    platform = _stats(spans[start:end + 1], spans[end].end - spans[start].start)
    return ramp, platform


def _highest_platform(spans, start, stop):
    best = None
    pending = {}
    end = start
    for first in range(start, stop):
        while end < stop and spans[end].end - spans[first].start < MIN_PLATFORM_SECONDS:
            end += 1
        if end >= stop:
            break
        window = spans[first:end + 1]
        level = median_low(span.running for span in window)
        matching = _matching_samples(window, level) if level else 0
        if not matching:
            continue

        candidate = (first, end, level)
        previous, previous_matching = pending.get(level, (None, 0))
        if previous and first <= previous[1] + 1:
            added = sum(_in_band(span, level) for span in spans[previous[1] + 1:end + 1])
            combined = previous_matching + added
            if 5 * combined >= 4 * (end - previous[0] + 1):
                candidate = (previous[0], end, level)
                matching = combined
        pending[level] = (candidate, matching)
        if best is None or _score(spans, candidate) > _score(spans, best):
            best = candidate
    return best


def _in_band(span, level):
    return abs(span.running - level) <= level // 10


def _matching_samples(window, level):
    if not _in_band(window[0], level) or not _in_band(window[-1], level):
        return 0
    matching = misses = 0
    for span in window:
        if _in_band(span, level):
            matching += 1
            misses = 0
        else:
            misses += 1
            if misses == 3:
                return 0
    return matching if 5 * matching >= 4 * len(window) else 0


def _score(spans, window):
    start, end, level = window
    return level, spans[end].end - spans[start].start, -spans[start].start


def _stats(spans, seconds):
    measured = sum(span.end - span.start for span in spans)
    if not measured or not math.isclose(measured, seconds, abs_tol=1e-6):
        return PhaseStats(seconds, None, None, None)
    running = sum((span.end - span.start) * span.running for span in spans) / measured
    waiting = sum((span.end - span.start) * span.waiting for span in spans) / measured
    return PhaseStats(seconds, running, waiting, max(span.waiting for span in spans))


def format_load_summary(ramp, platform, preemptions, recomputes, *, reason=None, busy=False, label="P侧或混部"):
    def fmt(value, precision):
        return "N/A" if value is None else format(value, precision)

    def duration(seconds):
        return "N/A" if seconds is None else f"{seconds:.1f}s"

    ramp = ramp or PhaseStats(None, None, None, None)
    platform = platform or PhaseStats(None, None, None, None)
    ramp_line = (
        f"[{label}·爬坡] 耗时={duration(ramp.seconds)} "
        f"running均值={fmt(ramp.running, '.2f')} waiting均值={fmt(ramp.waiting, '.2f')} "
        f"waiting峰值={fmt(ramp.waiting_peak, 'd')}"
    )
    platform_line = (
        f"[{label}·平台] 时长={duration(platform.seconds)} running均值={fmt(platform.running, '.2f')} "
        f"waiting均值={fmt(platform.waiting, '.2f')} "
        f"全量抢占={fmt(preemptions, 'd')} 全量重算={fmt(recomputes, 'd')}"
    )
    if reason:
        platform_line += f"（{reason}）"
    if busy:
        platform_line += " 基线有在途"
    return ramp_line, platform_line
