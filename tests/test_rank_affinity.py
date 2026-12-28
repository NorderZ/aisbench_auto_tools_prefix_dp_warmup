import argparse
import asyncio
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUITE = Path(__file__).resolve()


class FakeChat:
    def __init__(self, model, url, host_ip, host_port, stream=False, **kwargs):
        self.url = (url or f"http://{host_ip}:{host_port}") + "/v1/chat/completions"
        self.headers = {"Authorization": "Bearer test"}
        self.stream = stream

    async def stream_infer(self, request_body, output):
        await self._record(output, "stream")

    async def text_infer(self, request_body, output):
        await self._record(output, "text")

    async def _record(self, output, method):
        await asyncio.sleep(0)
        output.target = [self.url, self.headers.get("X-data-parallel-rank"), method]


def fake_bench():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    models = types.ModuleType("ais_bench.benchmark.models")
    model_api = types.ModuleType("ais_bench.benchmark.models.api_models.vllm_custom_api_chat")
    registry = types.ModuleType("ais_bench.benchmark.registry")
    models.VLLMCustomAPIChat = model_api.VLLMCustomAPIChat = FakeChat
    models.VLLMCustomAPIChatStream = FakeChat
    registry.MODELS = types.SimpleNamespace(register_module=lambda: lambda model: model)
    for module in (models, model_api, registry):
        sys.modules[module.__name__] = module

    model_cfg, = runpy.run_path("temp_api.py")["models"]
    model_type = model_cfg.pop("type")
    model = model_type(**model_cfg)
    inputs = Path("benchmark/ais_bench/datasets/gsm8k/test.jsonl").read_text().splitlines()
    method = model.stream_infer if model.stream else model.text_infer

    async def route():
        outputs = [types.SimpleNamespace(data_id=index) for index in range(len(inputs))]
        await asyncio.gather(*(method({}, output) for output in outputs))
        assert model.headers == {"Authorization": "Bearer test"}
        return [
            [json.loads(row)["question"], *output.target]
            for row, output in zip(inputs, outputs)
        ]

    routes = asyncio.run(route())
    with open("calls.jsonl", "a") as log:
        print(json.dumps({
            "batch_size": model_cfg["batch_size"],
            "output_len": model_cfg["max_out_len"],
            "request_rate": model_cfg["request_rate"],
            "command": sys.argv[1:],
            "routes": routes,
        }), file=log)

    failure = os.environ.get("TEST_WARMUP_FAILURE") if model_cfg["max_out_len"] == 1 else None
    if failure == "exit":
        raise SystemExit(23)
    if failure == "missing":
        return
    experiment = args.work_dir / "experiment"
    perf = experiment / "performances/model"
    perf.mkdir(parents=True, exist_ok=True)
    print(f"Current exp folder: {experiment}")
    rows = [{"id": index, "success": True} for index in range(len(inputs))]
    if failure == "failed":
        rows[0]["success"] = False
    if failure == "duplicate":
        rows[-1]["id"] = rows[0]["id"]
    (perf / "gsm8k_details.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (perf / "gsm8k.json").write_text("{}")


def fake_tool():
    # Use the actual dataset writer and CLI while substituting the tokenizer and services.
    sys.path.insert(0, str(ROOT))
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = object()
    sys.modules["transformers"] = transformers
    sys.modules["torch"] = types.ModuleType("torch")
    import generate_dataset

    generate_dataset.create_dataset = lambda path, length, count, flag: [
        "" if length == 0 else f"{'prefix' if flag else 'suffix'}-{index}" for index in range(count)
    ]
    generate_dataset.generate_unique_tokens = lambda path, seed, length, count: [
        f"unique-{index}" for index in range(count)
    ]
    config = types.ModuleType("config")
    config.__dict__.update(
        DATASET_PATH=str(Path("datasets").resolve()), WORK_PATH=str(Path("benchmark").resolve()),
        MODEL_NAME="test", MODEL_PATH=str(Path.cwd()), HOST_IP="127.0.0.1",
        HOST_PORT="8000", URL="", API_KEY="test", OUTPUT_DIR="./output",
        DEFAULT_PERFORMANCE_TEST="default_perf",
        POD_INFO=json.loads(os.environ.get("TEST_POD_INFO", '["127.0.0.1:8100", "[::1]:8101"]')),
    )
    if os.environ.get("TEST_OMIT_POD_INFO") == "1":
        del config.POD_INFO
    metrics = types.ModuleType("cal_prefix_hit_rate")
    metrics.get_prefix_cache_snapshot = lambda *args: ({}, {}, {}, {})
    results = types.ModuleType("save_file")
    results.get_data = lambda log, *args: ({}, "")
    results.save_log = results.save_csv = lambda *args: None
    for module in (config, metrics, results):
        sys.modules[module.__name__] = module
    runpy.run_path(str(ROOT / "aisbench_test.py"), run_name="__main__")


class RankAffinityTest(unittest.TestCase):
    def run_cli(self, *flags, failure="", warmup=True, pods=None, omit_pods=False):
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            shutil.copy2(ROOT / "default_api.py", cwd)
            (cwd / "benchmark/ais_bench/benchmark/configs/models/vllm_api").mkdir(parents=True)
            bench = cwd / "ais_bench"
            bench.write_text(
                "#!/bin/sh\n"
                f"exec {shlex.quote(sys.executable)} -B {shlex.quote(str(SUITE))} --fake-bench \"$@\"\n"
            )
            bench.chmod(0o755)
            env = dict(os.environ, PATH=f"{cwd}{os.pathsep}{os.environ['PATH']}",
                       TEST_WARMUP_FAILURE=failure, TEST_OMIT_POD_INFO="1" if omit_pods else "0")
            if pods is not None:
                env["TEST_POD_INFO"] = json.dumps(pods)
            env.pop("PYTHONPATH", None)
            phase_flags = ["--prefix_test"] if warmup else []
            result = subprocess.run(
                [sys.executable, "-B", str(SUITE), "--fake-tool",
                 "--dataset_type", "prefix_cache", "--dp", "2", *phase_flags,
                 "--prefix_num", "4", "--concurrency", "4", "--data_num", "10",
                 "--repeat_rate", "1", *flags],
                cwd=cwd, env=env, capture_output=True, text=True, timeout=20,
            )
            trace = cwd / "calls.jsonl"
            return result, [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []

    def test_config_without_pod_info_uses_existing_default_entry(self):
        for flags, warmup in ((('--dataset_type', 'normal'), False), ((), True),
                              (('--affinity_warmup',), False)):
            with self.subTest(flags=flags, warmup=warmup):
                baseline, expected = self.run_cli(*flags, warmup=warmup, pods=[])
                result, calls = self.run_cli(*flags, warmup=warmup, omit_pods=True)
                self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                # The isolated warmup output directory has a random suffix.
                for call, expected_call in zip(calls, expected):
                    work_dir = call['command'].index('--work-dir') + 1
                    expected_call['command'][work_dir] = call['command'][work_dir]
                self.assertEqual(calls, expected)

    def test_affinity_warmup_routes_prefixes_and_preserves_full_inference(self):
        for workload in ((), ("--length_min", "128", "--length_max", "256"), ("--reverse_dataset",)):
            with self.subTest(workload=workload):
                baseline, baseline_calls = self.run_cli("--request_rate", "3", *workload, warmup=False)
                self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
                result, calls = self.run_cli("--affinity_warmup", "--request_rate", "3", *workload, warmup=False)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                warmup, full = calls
                self.assertEqual(full, baseline_calls[0])
                self.assertEqual(warmup["batch_size"], 2)
                self.assertEqual(warmup["request_rate"], 0)
                self.assertEqual(len(warmup["routes"]), 4)
                for index, (prefix, endpoint, header, method) in enumerate(warmup["routes"]):
                    target = "http://[::1]:8101" if index % 2 else "http://127.0.0.1:8100"
                    self.assertEqual((prefix, endpoint, header, method),
                                     (f"prefix-{index}", target + "/v1/chat/completions", None, "stream"))

    def test_header_text_routes_both_stages_without_mutating_shared_headers(self):
        result, calls = self.run_cli("--rank_affinity", "--test_type", "text")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        warmup, full = calls
        for index, row in enumerate(full["routes"]):
            self.assertEqual(row, [f"prefix-{index % 4}", "http://127.0.0.1:8000/v1/chat/completions",
                                   str(index % 2), "text"])
            self.assertEqual(row, warmup["routes"][index % 4])

    def test_affinity_warmup_accepts_zero_repeat_rate(self):
        flags = ("--prefix_num", "2", "--concurrency", "3", "--repeat_rate", "0")
        baseline, baseline_calls = self.run_cli(*flags, warmup=False)
        self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
        result, (warmup, full) = self.run_cli("--affinity_warmup", *flags)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(full, baseline_calls[0])
        self.assertEqual(warmup["batch_size"], 2)
        self.assertEqual(warmup["routes"], [
            ["", "http://127.0.0.1:8100/v1/chat/completions", None, "stream"],
            ["", "http://[::1]:8101/v1/chat/completions", None, "stream"],
        ])

    def test_all_affinity_modes_require_even_prefix_distribution(self):
        for flag in ("--affinity_warmup", "--rank_affinity", "--pod_affinity"):
            for n in ("1", "3"):
                with self.subTest(flag=flag, prefix_num=n):
                    result, calls = self.run_cli(flag, "--prefix_num", n)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("整数倍", result.stderr)
                    self.assertEqual(calls, [])
        result, calls = self.run_cli("--prefix_num", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 2)

    def test_affinity_auto_routes_zero_or_one_pod_through_one_endpoint(self):
        for pods, address in (([], "127.0.0.1:8000"), (["[::1]:8101"], "[::1]:8101")):
            with self.subTest(pods=pods):
                result, calls = self.run_cli("--affinity_warmup", pods=pods)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                warmup, full = calls
                for index, route in enumerate(warmup["routes"]):
                    self.assertEqual(route, [
                        f"prefix-{index % 4}", f"http://{address}/v1/chat/completions",
                        str(index % 2), "stream",
                    ])
                self.assertTrue(all(
                    row[1:3] == ["http://127.0.0.1:8000/v1/chat/completions", None]
                    for row in full["routes"]
                ))

    def test_affinity_single_dp_uses_pod_without_header(self):
        result, calls = self.run_cli("--affinity_warmup", "--dp", "1", pods=["127.0.0.1:8100"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        warmup, full = calls
        self.assertTrue(all(row[1:3] == ["http://127.0.0.1:8100/v1/chat/completions", None]
                            for row in warmup["routes"]))
        self.assertTrue(all(row[1:3] == ["http://127.0.0.1:8000/v1/chat/completions", None]
                            for row in full["routes"]))

    def test_legacy_mode_keeps_prefix_replication_and_default_model(self):
        result, calls = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        warmup, full = calls
        self.assertEqual(len(warmup["routes"]), 8)
        self.assertEqual([row[0] for row in warmup["routes"]],
                         [f"prefix-{index // 2}" for index in range(8)])
        self.assertTrue(all(row[2] is None for row in full["routes"]))

    def test_affinity_can_skip_warmup_and_uses_dp_concurrency_when_enabled(self):
        result, calls = self.run_cli("--rank_affinity", warmup=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]["routes"]), 10)

        result, calls = self.run_cli("--rank_affinity", "--dp", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        warmup, full = calls
        self.assertEqual((warmup["batch_size"], full["batch_size"]), (1, 4))

    def test_failed_or_incomplete_warmup_stops_full_run(self):
        for failure in ("exit", "missing", "failed", "duplicate"):
            with self.subTest(failure=failure):
                result, calls = self.run_cli("--affinity_warmup", failure=failure)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(len(calls), 1, result.stdout + result.stderr)
                self.assertIn("AISBench warmup", result.stderr)

    def test_invalid_cli_combinations_fail_before_benchmark(self):
        for invalid in (("--rank_affinity", "--pod_affinity"),
                        ("--affinity_warmup", "--pod_affinity"),
                        ("--pod_affinity", "--reverse_dataset"),
                        ("--pod_affinity", "--dataset_type", "normal"),
                        ("--rank_affinity", "--prefix_num", "3")):
            with self.subTest(flags=invalid):
                result, calls = self.run_cli(*invalid)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(calls, [])

    def test_pod_validation_normalizes_addresses_and_rejects_duplicates(self):
        from rank_affinity import RankAffinity

        args = argparse.Namespace(affinity_warmup=True, rank_affinity=False, pod_affinity=False, dp=2, prefix_num=4,
                                  data_num=10, dataset_type="prefix_cache", dataset="none",
                                  reverse_dataset=False, test_accuracy=False)
        config = RankAffinity.from_args(args, ["Host1:8080", "[0:0:0:0:0:0:0:1]:8080"], 1)
        self.assertEqual(config.pods, ("host1:8080", "[::1]:8080"))
        for invalid in (["[::1]:8080", "[0:0:0:0:0:0:0:1]:8080"], ["::1:8080", "host:8080"],
                        ["pod-a:8080", "pod-b:8080", "pod-c:8080"]):
            with self.subTest(pods=invalid), self.assertRaises(ValueError):
                RankAffinity.from_args(args, invalid, 1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fake-bench"]:
        del sys.argv[1]
        fake_bench()
    elif sys.argv[1:2] == ["--fake-tool"]:
        del sys.argv[1]
        fake_tool()
    else:
        unittest.main()
