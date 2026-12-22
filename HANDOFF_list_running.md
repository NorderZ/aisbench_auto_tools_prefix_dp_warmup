# `--list-running` 初版接力

## 从哪里接手

| 项目 | 当前信息 |
| --- | --- |
| 仓库 | [NorderZ/aisbench_auto_tools_prefix_dp_warmup](https://github.com/NorderZ/aisbench_auto_tools_prefix_dp_warmup) |
| 接力分支 | `dev/list-running-stable-window` |
| 本地工作目录 | `/Users/norman/Documents/agent_file/codex_space/hanbao_1/rank_affinity_review_20261218/implementation` |
| 开发基线 | `dev/rank-affinity-minimal-20261218 @ de0f78b` |

同机接力可直接进入工作目录，先确认当前分支和提交，再配置 `POD_INFO` 运行压测。

```bash
cd /Users/norman/Documents/agent_file/codex_space/hanbao_1/rank_affinity_review_20261218/implementation
git branch --show-current
git log -4 --oneline
```

如果要在另一台机器上检出，可从本地目录导出 Git bundle，将文件传给接力方，再从该文件克隆分支。

```bash
git bundle create /tmp/aisbench-list-running-stable.bundle dev/list-running-stable-window
# 在收到 bundle 的机器运行
git clone --branch dev/list-running-stable-window /path/to/aisbench-list-running-stable.bundle aisbench-review
```

运行时可单独开启 `--list-running`。打开开关后，`POD_INFO` 只填要观测的实际 P 侧 vLLM 端点，`MODEL_NAME` 要与端点指标标签一致。混部引擎的结果代表该引擎的总负载。

## 先跑一档

沿用现有 86 或 87 的 `config.py` 和实验参数，追加 `--list-running`。下面用协调器入口演示单独开启观测。

```bash
python3 -u aisbench_test.py --dataset_type prefix_cache --prefix_test \
  --dp 8 --prefix_num 8 --concurrency 8 --data_num 32 \
  --input_len 131072 --output_len 1024 --repeat_rate 1.0 \
  --list-running
```

`-u` 是可选的 Python 参数，关闭标准输出和标准错误的缓冲，便于实时看日志。`--test_type` 默认是 `stream`，需要非流式时才指定 `--test_type text`。如果原命令使用亲和路由，也可以直接追加 `--list-running`。

86/87 的 `:11000/metrics` 已读到 `model_name="glm"`、`engine="0"` 的 `vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:num_preemptions_total`。已查样本没有重算尝试计数。后续按当前部署核对每个 `POD_INFO` 端点的角色、模型名和指标，确认全组覆盖。若压测环境设置了代理，将这些端点加入 `NO_PROXY`。

## 预期日志与验证

```text
[引擎爬坡] 耗时=3.0s running均值=2.00 waiting均值=2.33 waiting峰值=5
[引擎平台] 时长=20.0s running均值=4.00 waiting均值=4.00 全量抢占=0 全量重算=N/A
```

1. 保留 `--prefix_test` 跑一轮。监控在 full 子进程边界内启动，full 返回后输出爬坡与平台两行。原有 HBM 命中率采集照常执行。
2. 比较 C=8 与较高一档。保持原 summarizer，核对原表格和压测命令。平台由采样到的全 DP running 判定。waiting 在平台内为 0 或持续大于 0 都有效。AISBench 请求打点仅用于限定 full 发压边界和裁掉退坡。有在途基线时会在平台行提示，表示合计可能包含其他流量。
3. 核对抢占与重算。抢占取每个 engine 的阶段边界计数差后求和，缺失或观测到重置时显示 `N/A`。重算默认 `N/A`。只有现场确认存在独立、累积的重算尝试 counter 时，才设置 `LIST_RUNNING_RECOMPUTE_COUNTER` 为其完整指标名。不要用抢占次数或 `vllm:prompt_tokens_recomputed_total` 代填。PD 分离需要追查 D 侧抢占导致的回 P 重算时，在 D 或 Motor 侧核对相应事件。
4. 用当轮请求明细旁的 `engine_load_samples.jsonl` 复核。它记录了相对首次发送的时间、退坡边界、全 DP running/waiting 合计，以及缺采样的空值。历史版只保存了合计行，无法从旧日志拆出爬坡和平台。

## 验证边界

86 号机旧 C8 日志验证的是原活跃期统计。平台期版本需用真机的 full 请求明细和新采样文件核对分段。建议并排观察低负载、P 排队、D 限速三种情况，分开解读客户端并发和引擎负载。
