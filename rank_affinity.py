import ipaddress
import json
import logging
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RankAffinity:
    dp: int
    pods: tuple[str, ...]
    rank_header: bool

    @classmethod
    def from_args(cls, args, pod_info, repeat_rate):
        if not (args.affinity_warmup or args.rank_affinity or args.pod_affinity):
            return None
        if args.dataset_type != "prefix_cache" or args.dataset != "none":
            raise ValueError("亲和模式需要 --dataset_type prefix_cache，并使用工具生成的数据集")
        if args.test_accuracy:
            raise ValueError("亲和模式不支持 --test_accuracy")
        if args.dp < 1 or args.prefix_num < 1 or args.data_num < 1:
            raise ValueError("亲和模式需要正整数 --dp、--prefix_num 和 --data_num")
        if args.affinity_warmup and args.prefix_num % args.dp:
            base, extra = divmod(args.prefix_num, args.dp)
            logging.warning("亲和预热未均分：前 %d 个 rank 各 %d 条，其余各 %d 条。均分需 --prefix_num 为 --dp 的整数倍",
                            extra, base + 1, base)
        if not args.affinity_warmup:
            if args.reverse_dataset:
                raise ValueError("全量亲和路由不支持 --reverse_dataset")
            if args.prefix_num % args.dp:
                raise ValueError("全量亲和路由要求 --prefix_num 是 --dp 的整数倍")
            if repeat_rate <= 0:
                raise ValueError("全量亲和路由要求 --repeat_rate 大于 0")

        if args.rank_affinity:
            return cls(args.dp, (), rank_header=True)

        pods = tuple(_pod_authority(pod) for pod in (pod_info or ()))
        if len(set(pods)) != len(pods):
            raise ValueError("POD_INFO 不能包含重复地址")
        if (args.pod_affinity or len(pods) > 1) and len(pods) != args.dp:
            raise ValueError("按地址直连各 DP 时，POD_INFO 必须按 rank 顺序配置 --dp 个不同地址")
        rank_header = not args.pod_affinity and len(pods) <= 1 and args.dp > 1
        return cls(args.dp, pods, rank_header)

    def model_override(self, stream):
        options = dict(dp_size=self.dp, stream=stream, rank_header=self.rank_header)
        if self.pods:
            options["url"] = f"http://{self.pods[0]}"
            if len(self.pods) > 1:
                options["dp_endpoints"] = [f"http://{pod}/v1/chat/completions" for pod in self.pods]
        return (
            "\nfrom rank_affinity_model import VLLMRankAffinityChat\n"
            f"models[0].update(type=VLLMRankAffinityChat, **{options!r})\n"
        )


def _pod_authority(pod):
    try:
        host, _, port = pod.rpartition(":")
        if not port.isascii() or not port.isdecimal() or not 0 < int(port) < 65536:
            raise ValueError
        if host.startswith("[") and host.endswith("]"):
            if "%" in host:
                raise ValueError
            host = f"[{ipaddress.IPv6Address(host[1:-1])}]"
        elif not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
            raise ValueError
        else:
            host = host.lower()
        return f"{host}:{int(port)}"
    except (AttributeError, ValueError):
        raise ValueError(f"POD_INFO 地址无效 {pod!r}，应为 host:port 或 [IPv6]:port") from None


def run_affinity_stage(output_dir, summarizer, phase, expected_requests):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f"rank-{phase}-", dir=output_dir))
    stage_log = stage_dir / "aisbench.log"
    logging.info("AISBench %s 阶段输出目录 %s", phase, stage_dir)
    command = [
        "ais_bench", "--models", "vllm_api_chat_temp",
        "--datasets", "gsm8k_gen_0_shot_cot_str_perf", "--mode", "perf",
        "--summarizer", summarizer, "--work-dir", str(stage_dir),
        "--debug", "--num-warmups", "0",
    ]
    env = dict(os.environ)
    tool_dir = str(Path(__file__).resolve().parent)
    inherited_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (tool_dir, inherited_path)))
    with (
        stage_log.open("w", encoding="utf-8") as phase_output,
        open("aisbench.log", "a", encoding="utf-8") as run_output,
        open("aisbench_all.log", "a", encoding="utf-8") as all_output,
        subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace") as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)
            phase_output.write(line)
            run_output.write(line)
            all_output.write(line)
        if process.wait() != 0:
            raise RuntimeError(f"AISBench {phase} 退出码为 {process.returncode}，见 {stage_log}")

    _check_stage(stage_dir, phase, expected_requests)
    return stage_log


def _check_stage(stage_dir, phase, expected_requests):
    details = list(stage_dir.glob("*/performances/*/*_details.jsonl"))
    if len(details) != 1:
        raise RuntimeError(f"AISBench {phase} 未生成唯一的请求明细，见 {stage_dir}")

    detail_path, = details
    stem = detail_path.name.removesuffix("_details.jsonl")
    failed = detail_path.with_name(f"{stem}_failed.jsonl")
    if failed.exists() and failed.stat().st_size:
        raise RuntimeError(f"AISBench {phase} 有请求失败，见 {failed}")
    completed = set()
    with detail_path.open(encoding="utf-8") as rows:
        for row in rows:
            result = json.loads(row)
            data_id = result["id"]
            if (result["success"] is not True or type(data_id) is not int or data_id in completed
                    or not 0 <= data_id < expected_requests):
                raise RuntimeError(f"AISBench {phase} 单条请求失败或样本 ID 异常，见 {detail_path}")
            completed.add(data_id)
    if len(completed) != expected_requests:
        raise RuntimeError(f"AISBench {phase} 成功请求 {len(completed)}/{expected_requests}，见 {stage_dir}")
    if not detail_path.with_name(f"{stem}.json").is_file():
        raise RuntimeError(f"AISBench {phase} 缺少性能汇总，见 {stage_dir}")
