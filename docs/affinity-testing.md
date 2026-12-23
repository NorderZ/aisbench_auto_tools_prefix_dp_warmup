# 按 DP 做前缀亲和预热

`--affinity_warmup` 将不同前缀定向预热到指定 DP。全量推理沿用原数据集、推理入口和 AISBench 命令，由服务端决定请求落点。可与常规预热对照，观察服务端调度和缓存命中的变化。

## 拓扑与配置

常规测试沿用原有参数和预热行为。`--affinity_warmup` 默认关闭。开启后自动执行预热，复用已有的 `--dp` 作为实际 DP 数，并根据 `POD_INFO` 为预热自动选择单入口或逐 DP 直连。`POD_INFO` 填 `host:port` 或 `[IPv6]:port`。

| `POD_INFO` | 预热入口 | 选择 rank |
| --- | --- | --- |
| 空 | `URL` 或 `HOST_IP:HOST_PORT` 指定的默认推理入口 | DP 大于 1 时发送 `X-data-parallel-rank` |
| 一个地址 | 直接使用该地址的 HTTP chat API | DP 大于 1 时发送 `X-data-parallel-rank` |
| 多个地址 | 按 rank 顺序填写每个 DP 的独立 HTTP chat API | 按 rank 索引取地址，地址数须等于 `--dp` 且唯一 |

单入口内部 DP 的服务必须处理 rank header。单 DP 直连无需 header。多地址模式约定一个地址对应一个全局 DP rank。多地址且每个地址内部再管理多个 DP 的 hybrid 布局需要额外的拓扑映射，当前未支持。历史参数 `--rank_affinity` 和 `--pod_affinity` 保留在旧脚本中的显式路由行为，包括全量阶段。

## 数据、预热与请求

1. 使用工具生成的 `--dataset_type prefix_cache` 数据。每个前缀只生成一条预热样本。`--dp`、`--prefix_num` 和 `--data_num` 为正整数。`--repeat_rate` 沿用 `[0,1]` 范围，设为 0 时没有数据集公共前缀。
2. 预热按 `data_id % dp` 分配，并发上限是 DP 数，输出长度为 1。前缀数除以 DP 数有余数时，从 rank 0 开始分配剩余前缀。10 个前缀、8 个 DP 时，rank 0 和 1 各预热 2 个，其他 rank 各预热 1 个。若前缀数小于 DP 数，只预热前 `prefix_num` 个 rank。预热失败时停止本轮。
3. 全量阶段恢复默认 API 配置，使用原请求数据和顺序。`--reverse_dataset` 在全量阶段仍可用。温热缓存的实际命中取决于服务端如何调度全量请求。
4. 定向预热使用工具生成的前缀数据集，适用于性能测试。

```bash
python3 aisbench_test.py --dataset_type prefix_cache --affinity_warmup \
  --dp 8 --prefix_num 16 --concurrency 16 --data_num 64 \
  --input_len 4096 --output_len 128 --repeat_rate 1.0
```

使用上面的例子时，每个 rank 预热 2 个前缀，全量阶段总计发出 64 条请求。内部 DP 和逐 DP 直连共用同一命令，具体预热入口由 `POD_INFO` 决定。

全量并发 `--concurrency` 可以取任意受原 AISBench 配置支持的值。它与预热的 rank 分配独立。历史全量亲和模式仍要求前缀数是 DP 的整数倍。若去掉历史模式的这项校验，同一前缀在第二轮循环首次出现时就会换 rank。例如 10 个前缀、8 个 DP 时，第 11 条请求的前缀 0 会从首轮的 rank 0 变为 rank 2。

## 结果和实现位置

- 定向预热有独立的结果目录，工具确认预热明细中的样本成功且唯一后才执行全量。全量的 TPS、TTFT、TPOT 来自原 AISBench summarizer。
- P 侧 hit/query 的阶段差值可辅助核对预热效果。需确认 `MODEL_NAME` 匹配 `/metrics`。若要独立观察排队和平台，可追加 [`--list-running`](list-running-design.md)。
- `rank_affinity.py` 解析预热路由与生成配置。预热子进程通过 `PYTHONPATH` 导入 `VLLMRankAffinityChat`，由它设置请求级 URL 或 header。全量由默认 AISBench 模型执行。
