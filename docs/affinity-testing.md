# 按 DP 做前缀亲和测试

`--affinity` 让同一个前缀在预热和全量阶段落到同一个 DP rank。使用它可以验证目标 DP 的前缀缓存是否生效，也可以与未开启亲和的压测做对照。

## 拓扑与配置

常规测试沿用原有参数和预热行为。`--affinity` 默认关闭。开启后复用已有的 `--dp` 作为实际 DP 数，并根据 `POD_INFO` 自动选择单入口或逐 DP 直连。`POD_INFO` 填 `host:port` 或 `[IPv6]:port`。

| `POD_INFO` | 推理入口 | 选择 rank |
| --- | --- | --- |
| 空 | `URL` 或 `HOST_IP:HOST_PORT` 指定的默认推理入口 | DP 大于 1 时发送 `X-data-parallel-rank` |
| 一个地址 | 直接使用该地址的 HTTP chat API | DP 大于 1 时发送 `X-data-parallel-rank` |
| 多个地址 | 按 rank 顺序填写每个 DP 的独立 HTTP chat API | 按 rank 索引取地址，地址数须等于 `--dp` 且唯一 |

单入口内部 DP 的服务必须读取并执行 rank header。单 DP 直连无需 header。多地址模式约定一个地址对应一个全局 DP rank，适用于逐 DP 独立 API 端点。多地址且每个地址内部再管理多个 DP 的 hybrid 布局需要额外的拓扑映射，当前未支持。对现有脚本，`--rank_affinity` 仍可强制默认入口加 header，`--pod_affinity` 仍可强制逐 rank 地址。原本只把 `POD_INFO` 用于 metrics 的脚本，在迁移前要确认入口选择。

## 数据、预热与请求

1. 使用工具生成的 `--dataset_type prefix_cache` 数据。亲和模式下每个前缀只生成一条预热样本，`--prefix_num` 须为 DP 数的正整数倍，`--repeat_rate` 须大于 0。
2. 加 `--prefix_test` 时，先跑一轮前缀数据，预热并发上限是 DP 数，输出长度为 1。每个 DP 只预热分到它的 `prefix_num / dp` 个前缀。前缀数等于 DP 数时，每个 DP 预热一个。预热失败时停止本轮。
3. 全量数据按前缀顺序循环，执行时沿用生成的数据集顺序。前缀编号为 `i` 的样本出现在位置 `i + k × prefix_num`，因 `prefix_num` 是 DP 的倍数，`data_id % dp` 始终得到相同 rank。和预热一样，单入口用 header 指定 rank，逐 DP 直连用这个 rank 选择 `POD_INFO` 中的地址。同一映射适用于流式和非流式请求。
4. 自定义外部数据集、`--reverse_dataset` 和精度测试不属于当前亲和模式。若不做预热，可省略 `--prefix_test`。

```bash
python3 aisbench_test.py --dataset_type prefix_cache --prefix_test --affinity \
  --dp 8 --prefix_num 16 --concurrency 16 --data_num 64 \
  --input_len 4096 --output_len 128 --repeat_rate 1.0
```

使用上面的例子时，每个 rank 预热 2 个前缀，全量处理 8 条请求。内部 DP 和逐 DP 直连共用同一命令，具体入口由 `POD_INFO` 决定。

## 结果和实现位置

- 预热与全量使用各自的结果目录。工具确认每轮请求明细中的样本成功且唯一，才继续或输出结果。全量的 TPS、TTFT、TPOT 来自原 AISBench summarizer。
- P 侧 hit/query 的阶段差值可辅助核对预热效果。需确认 `MODEL_NAME` 匹配 `/metrics`。若要独立观察排队和平台，可追加 [`--list-running`](list-running-design.md)。
- `rank_affinity.py` 解析模式与生成配置。注册的 `VLLMRankAffinityChat` 仅设置请求级 URL 或 header，流式和文本响应解析沿用 AISBench 父类。推理子进程通过 `PYTHONPATH` 导入模型模块。
