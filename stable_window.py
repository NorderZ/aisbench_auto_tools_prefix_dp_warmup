"""Read the full run's request timing and reuse AISBench's steady-state selector."""

import json
import logging
import math
import os
import re
import sqlite3
from contextlib import closing, redirect_stderr
from pathlib import Path


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def stable_window(stage_log, offset, max_concurrency):
    from ais_bench.benchmark.calculators.stable_perf_metric_calculator import StablePerfMetricCalculator

    detail_path = _request_details(stage_log, offset)
    calculator = StablePerfMetricCalculator()
    calculator.max_concurrency = int(max_concurrency)
    calculator.logger = logging.Logger(__name__, level=logging.CRITICAL)
    request_times = _request_times(detail_path)
    # The upstream selector emits a progress bar. Keep the existing benchmark output.
    with open(os.devnull, "w") as sink, redirect_stderr(sink):
        calculator._get_requests_id(request_times)
    start, end = map(float, calculator.stage_section)
    if end <= start:
        raise ValueError("AISBench 稳态窗口没有正时长")
    return start, end


def _request_details(stage_log, offset):
    work_dir = None
    marker = "Current exp folder:"
    with Path(stage_log).open("rb") as log:
        log.seek(offset)
        for row in log:
            line = _ANSI_ESCAPE.sub("", row.decode("utf-8", errors="replace"))
            if marker in line:
                work_dir = Path(line.split(marker, 1)[1].strip())
    details = list(work_dir.glob("performances/*/*_details.jsonl")) if work_dir else []
    if len(details) != 1:
        raise ValueError("本轮缺少唯一的 AISBench 请求明细")
    return details[0]


def _request_times(detail_path):
    from ais_bench.benchmark.openicl.icl_inferencer.output_handler.db_utils import load_all_numpy_from_db

    timing = {"id": [], "start_time": [], "end_time": []}
    databases = {}
    with detail_path.open(encoding="utf-8") as rows:
        for row in rows:
            detail = json.loads(row)
            if detail["success"] is not True:
                raise ValueError("本轮 AISBench 请求明细含失败请求")
            points = detail["time_points"]
            if isinstance(points, dict):
                db_name = detail["db_name"]
                if Path(db_name).name != db_name:
                    raise ValueError("AISBench 请求明细中的数据库名无效")
                if db_name not in databases:
                    db_path = detail_path.parent / "db_data" / db_name
                    if not db_path.is_file():
                        db_path = detail_path.parent / "tmp" / f"tmp_{db_name}"
                    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as db:
                        databases[db_name] = load_all_numpy_from_db(db)
                points = databases[db_name][points["__db_ref__"]]
            start, end = float(points[0]), float(points[-1])
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError("AISBench 请求打点无效")
            timing["id"].append(detail["id"])
            timing["start_time"].append(start)
            timing["end_time"].append(end)
    return timing
