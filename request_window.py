"""Read the request timing that bounds the offered-load portion of a full run."""

import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def request_window(stage_log, offset):
    detail_path = _request_details(stage_log, offset)
    starts, ends = _request_times(detail_path)
    last_send = max(starts)
    # After the final send, the next completion starts draining without replenishment.
    drain_start = min(end for end in ends if end > last_send)
    return detail_path, (min(starts), drain_start)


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
    detail_path, = details
    dataset = detail_path.name.removesuffix("_details.jsonl")
    if not detail_path.with_name(f"{dataset}.json").is_file():
        raise ValueError("本轮 AISBench 缺少性能汇总")
    failed = detail_path.with_name(f"{dataset}_failed.jsonl")
    if failed.exists() and failed.stat().st_size:
        raise ValueError("本轮 AISBench 有失败请求")
    return detail_path


def _request_times(detail_path):
    from ais_bench.benchmark.openicl.icl_inferencer.output_handler.db_utils import load_all_numpy_from_db

    starts, ends = [], []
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
            starts.append(start)
            ends.append(end)
    return starts, ends
