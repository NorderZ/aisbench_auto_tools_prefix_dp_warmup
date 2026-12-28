# aisbench_auto_tools_prefix

# 最新更新（2026/8/14）
1、并发获取vllm metrics信息
2、优化prefix cache命中率计算和日志存储
3、优化前缀数据集测试逻辑

# 适用场景

1、模型性能测试

2、prefix cache性能测试

3、指定gsm8k格式数据集的性能测试，如medium2

4、指定gsm8k格式数据集的精度测试

5、利用本工具生成数据集

# 使用方法

进入带[aisbench](https://github.com/AISBench/benchmark)的环境，下载本工具（mindie/vllm镜像均已打包aisbench） -> 修改本工具的config.py -> 运行python命令

## 一、修改config.py

**注：脚本会自动生成数据集，需先创建存放生成数据集的文件夹，eg：mkdir /mnt/path_to_store_dataset**

```
# 数据集文件夹路径，需可访问(请使用绝对路径)
DATASET_PATH = "/home/dataset"

# aisbench 工作路径, 为 git clone aisbench 后得到的 benchmark 目录的绝对路径
# 可通过命令 `pip show ais-bench-benchmark` 查询location
WORK_PATH = "/home/benchmark"

# 服务化配置的模型名称
MODEL_NAME = "ds"
# 模型权重路径, 用于读取 tokenizer
MODEL_PATH = "/home/weights/model_weights"
# 请求目的 IP
HOST_IP = "141.xx.xx.xx"
# 请求目的端口
HOST_PORT = "8004"

# 鉴权信息
API_KEY = ""

# 如果使用稳态测试请将该字段设置为 "stable_stage"
DEFAULT_PERFORMANCE_TEST = "default_perf"

# aisbench输出日志保存路径
OUTPUT_DIR = "./outputs/default"

# 各节点信息，格式为 ["{ip}:{port}"]
# 用于查询vllm metrics计算各个dp域的prefix cache命中率，不配置默认为HOST_IP:HOST_PORT
# --affinity_warmup 用此列表选预热入口，空列表沿用默认推理入口
# PD分离场景请填写各个P节点的IP和对应dp域的port
# POD_INFO = ["141.xx.xx.11:8000","141.xx.xx.12:8000"]
POD_INFO = []
```

缓存计数按 `MODEL_NAME` 精确匹配 `/metrics` 中的 `model_name` 标签；两者应保持一致。
每个节点的一次采样只发送一次请求，同时读取 normal/external 的 queries 和 hits。
缺失的指标保持空值，由现有命中率统计跳过，不会补成零命中。
单独调用 `get_prefix_queries_total` 或 `get_prefix_hits_total` 时仍可省略模型名，
但仅接受单模型响应；多模型响应需显式传入 `model_name`。

## 二、参数详解

`python3 aisbench_test.py --help`可查看所有参数

| 参数名| type |释义 |
| --- | --- | --- |
| --input_len | int|输入长度|
| --output_len | int|输出长度 |
| --data_num | int | 数据集条数 |
| --concurrency | int |系统最大并发数 |
| --request_rate | float |请求频率，默认0  |
| --test_type | str |text or stream，测试流式or非流式，默认流式即stream |
| --dataset | str | 数据集路径，可指定测试数据集，仅限gsm8k格式 |
| --repeat | int | 单条命令的测试次数，默认值1，注：数据采集功能只能采集最后一次测试数据 |
| --enable_think | bool | DeepSeek V3.1模型开启think功能，默认值false |
| --test_accuracy | bool | 测试精度，仅支持gsm8k数据集，默认值false |
| --npu_num | int | npu卡数，用于计算单卡吞吐，默认值1 |
| --dataset_type| str | normal or prefix_cache，一般数据集or带前缀数据集，默认值normal|
| --prefix_num | int | 前缀个数，默认值1 |
| --repeat_rate| str | 数据集前缀重复率，默认值 0，支持百分比（如 "50%"）或小数（如 "0.5"） |
| --prefix_test| bool | 是否在全量数据集测试前，先测试一遍前缀，默认值false|
| --seed| int | 随机种子，仅适用生成带前缀数据集，不同seed生成的随机token不重复，默认值1 |
| --dp | int | 默认 1，PD 填 P 侧 DP 数，混部填实际 DP 数。普通模式的副本数不保证实际落点 |
| --affinity_warmup | bool | 开启按 DP 定向预热，根据 `POD_INFO` 自动选择预热入口，默认 false。全量推理沿用原配置 |
| --list-running | bool | 全量压测时采集 `POD_INFO` 和可选 `D_METRICS_PODS` 的引擎状态，分段输出爬坡和服务端平台期，默认 false |
| --reverse_dataset | bool | 按 prefix_num 分块生成回文全量数据集，默认 false |
| --length_mean | int|输入长度均值|
| --length_std | int|输入长度标准差|
| --length_min | int|输入长度最小值|
| --length_max | int|输入长度最大值|
| --reset_corpus | bool | 压测前清理数据集已使用记录（picked_ids.txt），默认 false |

### ※ 数据集生成逻辑

前缀：随机挑选一条未使用的GSM8K数据，重复/截取到输入长度input_len

后缀：随机挑选一条GSM8K数据（可能重复），重复/截取到固定长度

完整数据集 = 前缀 + 3个随机token（--seed控制） + 后缀

### ※ 前缀数据集结构说明

1、前缀重复率50%：指每条请求的前50%能在kv cache中命中

```
# 数据集示例
abc123
abc456
abc789
...
```

2、前缀个数：指前缀种类

```
# 前缀重复率50%，2个前缀数据集示例
abc123
def456
abc789
def!@#
...
```

3、随机种子seed：seed不同则生成的随机token不同

```
# 前缀重复率50%，前缀个数1，不同seed的数据集示例

# seed=1
${prefix_data1}qwe${suffix_data1}
${prefix_data1}rty${suffix_data2}
...

# seed=2
${prefix_data2}!@#${suffix_data1}
${prefix_data2}%^&${suffix_data2}
...
```

4、回文数据集

假设前缀为a b c，全量数据集默认顺序是

```
a1 b1 c1 a2 b2 c2 a3 b3 c3
```
相同前缀的请求间有间隔，不利于"预热→命中"。

`--prefix_test` 的预热阶段按**正序** `a → b → c` 把前缀写进缓存，加 `--reverse_dataset` 后会将全量数据集做成回文顺序，再发送请求：

```
c1 b1 a1 a2 b2 c2 c3 b3 a3
```
这能有效避免连续驱逐导致命中率为0的极端情况


## 三、命令示例

**注：测试prefix cache功能需先预热前缀，保证跑完整数据集时存在命中**

1、测试2k/2k不带前缀的gsm8k数据集性能

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10
`

2、测试2k/2k不带前缀的gsm8k数据集性能，开启**思考模式**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --enable_think
`

3、测试2k/2k带前缀的gsm8k数据集性能，前缀个数1，数据集前缀重复率50%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 0.5 --prefix_test --dp 2
`

4、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率73%，不预热前缀直接跑完整数据集

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --request_rate 10 --dataset_type prefix_cache --repeat_rate 73% --seed 200 --prefix_num 3
`

5、测试8k~128k**不定长**，平均32k，带前缀的gsm8k数据集性能，数据集前缀重复率90%，dp 2，**先预热前缀**

`
python3 aisbench_test.py --input_len 32768 --output_len 300 --data_num 32 --concurrency 8 --request_rate 0 --dataset_type prefix_cache --repeat_rate 90% --prefix_test --dp 2 --length_mean 32768 --length_std 49152 --length_min 8192 --length_max 131072
`

6、测试指定数据集性能（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/medium2.jsonl" --output_len 20 --concurrency 1024
`

7、测试指定数据集精度（仅限**gsm8k**格式）

`
python3 aisbench_test.py --dataset "/mnt/path_to_dataset/precision_dataset.jsonl" --output_len 1024 --concurrency 64 --request_rate 4 --test_accuracy
`

8、测试2k/2k带前缀的gsm8k数据集性能，前缀个数3，数据集前缀重复率90%，**先预热前缀**（仅限**gsm8k**格式），使用回文顺序的数据集，在压测前清理语料池

`
python3 aisbench_test.py --input_len 2048 --output_len 2048 --data_num 160 --concurrency 40 --dataset_type prefix_cache --prefix_num 3 --repeat_rate 0.9  --prefix_test --reverse_dataset --reset_corpus
`

## 四、结果获取

1、性能结果获取（暂未支持精度结果获取，需在日志中查看）：
`aisbench_result.csv`

2、当前命令aisbench日志：
`aisbench.log`

3、已运行命令的aisbench日志：
`aisbench_all.log` 或者 `outputs/default/时间戳/aisbench.log`

4、命中率获取：
见打屏日志

## 五、语料池清理

生成数据集时，工具会从 `GSM8K.jsonl` 里逐条取**未使用**的文本作为前缀，已用行号记录在 `picked_ids.txt` 中。这个记录只增不减，而内置语料只有 1319 行，所以：

| prefix_num | 大约能跑多少次 |
| --- | --- |
| 1 | 1319 |
| 3 | 439 |
| 6 | 219 |

**记录用完时任务会直接失败**，所以请及时清理语料池。

清理方式：在压测命令中加：--reset_corpus 


# FAQ（常见问题）

## 1、出现ERROR日志：前缀池生成失败/生成数据集失败（语料已耗尽）

解决方案：清理语料池使用记录后重试

```
python3 aisbench_test.py --reset_corpus <其余参数保持不变>
```

或直接删除 `picked_ids.txt`。

## 2、加载tokenizer报错

解决方案：检查当前transformers版本是否适配模型，如GLM5需更新mindie/vllm镜像内transformers版本

## 3、ais_bench: error: unrecognized arguments: --num-warmups

解决方案：修改aisbench_test.py，搜索并删除 `--num-warmups 0`

※ `--num-warmups`参数为aisbench最新版本功能，使用时需配置为0，详情参考[aisbench github](https://github.com/AISBench/benchmark)官网，文档路径：docs/source_zh_cn/base_tutorials/all_params/cli_args.md

## 4、常用shell固定并发测试脚本

```
bs=(1 8 16 24 32 40 48 56)
for i in ${bs[@]}
do
        python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num $(($i * 4)) --concurrency $i --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.5  --seed $i --prefix_num 1 --prefix_test
done
```

## 5、打屏不显示prefix cache命中率信息

只有开启--prefix_test才会打印命中率信息，其余情况可参考【2）b.发送curl命令】在测试前后分别发送curl命令获取metrics信息，自行计算命中率，计算公式如下：

hit rate = (第二次查询prefix_cache_hits - 第一次查询prefix_cache_hits) / (第二次查询prefix_cache_queries - 第一次查询prefix_cache_queries)

------------解决方案分界线------------

1）检查config.py里的POD_INFO是否配置正确。

PD混部：配置主节点的IP和PORT。

PD分离：配置P节点的IP和对应DP域的PORT

2）按照以下步骤手动验证是否能正确获取vllm metrics信息

a. 关闭proxy代理
```
unset http_proxy
unset https_proxy
```
b. 发送curl命令
```
curl -s http://{ip_address}:{port}/metrics | grep prefix
```
正常情况返回vllm:prefix_cache_queries和vllm:prefix_cache_hits信息

## 按 DP 定向预热

使用 `--affinity_warmup` 和工具生成的 `--dataset_type prefix_cache` 数据集。开关默认关闭，开启后自动执行预热，复用已有的 `--dp` 指定实际 DP 数，并根据 `POD_INFO` 自动选择单入口或逐 DP 直连。下表只用于预热路由。

| `POD_INFO` 配置 | 预热路由 |
| --- | --- |
| 空列表 | 用 `URL` 或 `HOST_IP:HOST_PORT` 指定的默认推理入口 |
| 一个地址 | 直接请求该地址的 `/v1/chat/completions` |
| 多个地址 | 按 rank 顺序直连，地址必须唯一且数量等于 `--dp` |

空列表或单地址时，如果 `--dp > 1`，请求带 `X-data-parallel-rank`，服务入口必须支持该 header。单 DP 和逐 DP 地址直连无需该 header。填写地址时使用 `host:port` 或 `[IPv6]:port`。Motor 的 PD 分离部署应填写提供 chat API 和 `/metrics` 的 P 侧 DP 端点。多地址且某些地址内部还有多个 DP 的混合布局超出当前自动路由支持范围。

每个前缀只生成一条预热数据，发送给 rank `i % dp`。预热并发上限为 DP 数。前缀数必须是 DP 数的正整数倍，否则在发压前退出。普通 `--prefix_test` 不受该限制。预热验证通过后，全量阶段沿用原数据集、请求顺序、推理入口和 AISBench 命令，由服务端负责调度。

例如，DP=8、16 个前缀、16 并发，每个 rank 预热 2 个前缀，正式发送 128 条以覆盖一轮副本。

```bash
python3 aisbench_test.py --dataset_type prefix_cache --affinity_warmup \
  --dp 8 --prefix_num 16 --concurrency 16 --data_num 128 \
  --input_len 4096 --output_len 128 --repeat_rate 1.0
```

| 参数 | 定向预热条件 |
| --- | --- |
| 数据集 | 使用 `--dataset_type prefix_cache` 及工具生成的数据集。外部 `--dataset` 和 `--test_accuracy` 不适用。 |
| `--dp`、`--prefix_num`、`--data_num` | 正整数。`--prefix_num % --dp` 必须为 0。 |
| `--repeat_rate` | 沿用 `[0,1]` 或 `0%–100%`。设为 0 时没有数据集公共前缀，后端按当前服务配置处理生成的请求。 |
| `--concurrency`、`--request_rate`、`--output_len` | 用于全量阶段。预热使用 DP 并发上限、请求速率 0 和输出长度 1。 |
| `POD_INFO` | 遵循上表的地址格式和数量约定。 |

仅预热亲和仍支持 `--reverse_dataset`。均分预热不保证正式请求回到同一 rank。全量数据保持原顺序规则，100% 重复时普通全量按 DP 连续复制前缀再截取，因此条数不足时可能没有覆盖全部前缀。

| 路由模式 | 预热 | 正式请求 |
| --- | --- | --- |
| `--prefix_test` | 普通 | 服务端调度 |
| `--affinity_warmup` | 自动定向到一个 rank | 服务端调度 |
| `--rank_affinity` / `--pod_affinity` | 加 `--prefix_test` 后按 rank 定向 | 按行号指定 rank header / 直连对应地址 |

仅预热亲和可用于混部或 PD。全程亲和需要服务端支持指定路由，PD 时须另确认入口能完成整条推理链路。全部亲和选项互斥，均要求前缀数整除分配。

定向预热日志和 AISBench 产物写到 `OUTPUT_DIR/rank-warmup-*`。预热退出失败、缺少性能汇总或请求明细缺失、重复或失败时，工具停止本轮。全量结果沿用原输出位置。预热依赖 AISBench 提供样本索引和性能请求明细，接口基线为 AISBench `5ea3efc` 和 mmengine 0.10.7。

## 查看 P 侧或混部及可选 D 侧的 running 和 waiting

在性能命令中追加 `--list-running`。PD 分离时 `POD_INFO` 只填写 P 端点，混部时填写混部引擎端点。`MODEL_NAME` 应与指标的同名标签一致。输出合计对应所配置引擎的范围，PD 分离时 `--dp` 填 P 的 DP 数，D 节点只需另配 `D_METRICS_PODS`。开关可独立于 `--affinity_warmup` 使用。内部 DP 可配置单个端点，前提是其 `/metrics` 提供全部目标 DP 的 `engine` 序列。

### PD 分离示例

```python
# config.py，推理入口仍按原配置指向 PD proxy
POD_INFO = ["p-host:18100"]
D_METRICS_PODS = ["d-host:18101"]
```

```bash
python3 aisbench_test.py --dataset_type prefix_cache --prefix_test --list-running \
  --dp 1 --prefix_num 8 --concurrency 8 --data_num 32 --repeat_rate 1 \
  --input_len 131072 --output_len 1024 --test_type stream --seed 42
```

P DP1 不需要定向预热。D 地址只用于读指标，不能加入 P 的预热列表。关闭 `--list-running` 不访问 D 指标。字段缺省或为空时仍只输出原来的 P 侧或混部三行。启用后在同一次全量测试中独立采集 D，追加三行，例如：

```text
[D侧·采样] DP 指标覆盖 8/8（按观测引擎）
[D侧·爬坡] 耗时=12.0s running均值=7.50 waiting均值=0.25 waiting峰值=2 首次活跃=+1.0s
[D侧·平台] 时长=68.0s running均值=15.80 waiting均值=0.40 全量抢占=0 全量重算=N/A 平台区间=+13.0~81.0s
```

D 分母取本轮按地址和 engine 观测到的引擎数，每个端点至少计一个。请避免配置同一组指标的多个副本。单地址可包含多个 engine，始终没有暴露的引擎无法自动发现。采样缺失或未形成平台时相应项为 N/A，不影响其他侧的有效结果。P 和 D 分别选择最高持续平台，起止可能不同。D 的时间偏移相对正式首发，逐秒文件 `engine_load_samples_d.jsonl` 与 P 的 `engine_load_samples.jsonl` 共用时间原点，可按秒查看 D 低负载时 P 是否同时排队。

### 统计口径

工具只在全量压测时独立轮询各端点，目标间隔约 1 秒。`[P侧或混部·采样] DP 指标覆盖 8/8` 表示发压窗口最后一轮同时读到 running 和 waiting 的 DP 数，窗口内曾低于末次值时附上最低值，例如 `DP 指标覆盖 8/8（最低 7/8）`。分母至少覆盖 `--dp` 和各端点观测到的引擎，每个端点至少计一个。覆盖数衡量 `/metrics` 采样完整性。窗口内始终未采齐才打采样告警，推理成功与否以 AISBench 请求结果为准。采样完整后可恢复全 DP 合计，部分采样不会计入平台。

AISBench 请求明细提供发压边界，范围从首次发出请求到最后一次发出请求后的首个完成。平台由所有 DP 合计的 running 选出。候选窗口至少 10 秒，至少 80% 的有效样本处于其运行水平的波动带，波动带宽取运行水平的 10% 向下取整。连续三次偏离会截断候选，缺失采样会断开区间。按持续的 running 水平选最高平台，同档优先选较长的一段。waiting 只参与统计。客户端并发上限和发送速率沿用原配置，两者均不作为平台门槛。

爬坡从首次观测到引擎活动到所选平台开始，输出耗时、平均 running、平均 waiting 和 waiting 峰值。平台输出时长、平均 running 和平均 waiting。平均值按时间加权。缺少请求明细、有效采样或合格平台时，相关字段显示 `N/A`。端点合计采样写到当轮请求明细旁的 `engine_load_samples.jsonl`，用于复算。原 AISBench 命令、summarizer 和统计表格沿用原配置。

抢占按 `vllm:num_preemptions_total` 的全量阶段差值计算。只有确认现场存在专用的重算尝试 counter 时，才在 `config.py` 中填入其完整名称 `LIST_RUNNING_RECOMPUTE_COUNTER`。未配置或采样不完整时，重算显示 `N/A`。采样读取的是所配置引擎的总负载，同一端点上的其他请求也会计入。
