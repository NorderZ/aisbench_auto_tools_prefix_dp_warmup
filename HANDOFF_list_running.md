# `--list-running` 初版接力

## 从哪里接手

| 项目 | 当前信息 |
| --- | --- |
| 仓库 | [NorderZ/aisbench_auto_tools_prefix_dp_warmup](https://github.com/NorderZ/aisbench_auto_tools_prefix_dp_warmup) |
| 接力分支 | `latest` |
| 开发基线 | `latest @ 05d0c73` |

进入接力分支对应的 checkout，确认当前分支和提交，再配置 `POD_INFO` 运行压测。

```bash
git branch --show-current
git log -4 --oneline
```

如果要在另一台机器上检出，可从本地目录导出 Git bundle，将文件传给接力方，再从该文件克隆分支。

```bash
git bundle create /tmp/aisbench-list-running-stable.bundle latest
# 在收到 bundle 的机器运行
git clone --branch latest /path/to/aisbench-list-running-stable.bundle aisbench-review
```

运行时可单独开启 `--list-running`。PD 分离时在 `POD_INFO` 中只填 P 端点，混部时填写混部引擎端点。`MODEL_NAME` 要与端点指标标签一致。打印值合计的是配置范围内的引擎负载，可选配置 `D_METRICS_PODS`，同次全量采集 D 侧并单列三行结果，逐秒样本保存到 `engine_load_samples_d.jsonl`。

## 先跑一档

沿用现有 `config.py` 和实验参数，追加 `--list-running`。以下示例对应 P DP1。仅预热亲和和全程亲和都要求前缀数是 DP 的正整数倍。

```bash
python3 -u aisbench_test.py --dataset_type prefix_cache --prefix_test \
  --dp 1 --prefix_num 8 --concurrency 8 --data_num 32 \
  --input_len 131072 --output_len 1024 --repeat_rate 1.0 \
  --list-running
```

`-u` 是可选的 Python 参数，关闭标准输出和标准错误的缓冲，便于实时看日志。`--test_type` 默认是 `stream`，需要非流式时才指定 `--test_type text`。需要按 DP 定向预热时，可将示例中的 `--prefix_test` 换为 `--affinity_warmup`。全量请求仍走原推理入口。

按当前部署核对每个 `POD_INFO` 端点的角色、模型名和 `engine` 标签，确认 running、waiting 和抢占计数覆盖全部目标 DP。若压测环境设置了代理，将这些端点加入 `NO_PROXY`。

## 预期日志与验证

```text
[P侧或混部·采样] DP 指标覆盖 1/1
[P侧或混部·爬坡] 耗时=3.0s running均值=2.00 waiting均值=2.33 waiting峰值=5
[P侧或混部·平台] 时长=20.0s running均值=4.00 waiting均值=4.00 全量抢占=0 全量重算=N/A
[D侧·采样] DP 指标覆盖 8/8（按观测引擎）
[D侧·爬坡] 耗时=5.0s running均值=3.00 waiting均值=0.00 waiting峰值=0 首次活跃=+1.0s
[D侧·平台] 时长=20.0s running均值=8.00 waiting均值=0.00 全量抢占=0 全量重算=N/A 平台区间=+6.0~26.0s
```

1. 保留 `--prefix_test` 跑一轮。监控在 full 子进程边界内启动，full 返回后输出 DP 指标覆盖、爬坡和平台。原有 HBM 命中率采集照常执行。
2. 比较 C=8 与较高一档。保持原 summarizer，核对原表格和压测命令。平台由采样到的全 DP running 判定。waiting 在平台内为 0 或持续大于 0 都有效。AISBench 请求打点仅用于限定 full 发压边界和裁掉退坡。有在途基线时会在平台行提示，表示合计可能包含其他流量。
3. 核对抢占与重算。抢占取每个 engine 的阶段边界计数差后求和，缺失或观测到重置时显示 `N/A`。重算默认 `N/A`。只有现场确认存在独立、累积的重算尝试 counter 时，才设置 `LIST_RUNNING_RECOMPUTE_COUNTER` 为其完整指标名。不要用抢占次数或 `vllm:prompt_tokens_recomputed_total` 代填。PD 分离需要追查 D 侧抢占导致的回 P 重算时，在 D 或 Motor 侧核对相应事件。
4. 用当轮请求明细旁的 `engine_load_samples.jsonl` 复核。它记录了相对首次发送的时间、退坡边界、全 DP running/waiting 合计，以及缺采样的空值。历史版只保存了合计行，无法从旧日志拆出爬坡和平台。

## 验证边界

早期 C8 真机日志验证的是原活跃期统计。平台期版本需用真机的 full 请求明细和新采样文件核对分段。建议并排观察低负载、P 排队、D 限速三种情况，分开解读客户端并发和引擎负载。
