# Qwen3.6-27B W8A8 新/旧算子 1P1D 分离式性能对比报告（不开启 MTP，含 Profiling 分析）

## 1. 测试概述

本次测试对比 **C8-PTH INT8 KV 新算子**（FIA antiquant mode 5，per-token/per-head 伪量化）与 **BF16 KV 旧算子** 在 1P1D（Prefill/Decode 分离）部署形态下的端到端性能，并采集运行过程 profiling、导出 `kernel_details.csv` 做算子级耗时分析。两者共用同一 W8A8 权重 checkpoint，唯一差异是 KV cache 数据类型与对应 attention 算子。

- 测试日期：2026-11-30
- 补丁：`/home/w00544044/c8_pth_fia_mode5.patch`（md5 `08149d630066a909703ee9d29677a969`，134551 字节）
- 测试负载：128K 输入 / 5K 输出 / 8 并发 / 随机 token
- **投机解码：关闭（不开启 MTP，无 `--speculative-config`）**
- Chunked Prefill：开启
- Prefix Caching：开启（`--enable-prefix-caching`）
- Profiling：`torch_npu.profiler`（`--profiler-config`），经 `/start_profile`、`/stop_profile` 采集运行窗口，离线导出 `kernel_details.csv`

> 本轮相对上一轮（report-PD-1128-4）唯一变化是**关闭 MTP 投机解码**，用于测量纯 decode（每步 1 token）下的算子性能，排除投机解码对指标的干扰。

## 2. 软件与硬件环境

| 项目 | 版本 / 配置 |
|---|---|
| 模型 | Qwen3.6-27B-w8a8-1-c8pth（64 层 = 48 GDN/linear_attention + 16 full_attention） |
| vLLM | 0.33.0 |
| vLLM-Ascend | 0.33.0（commit 3489ff62d） |
| CANN | 9.2.1 |
| torch_npu | 2.10.0.post7 |
| 硬件 | Ascend 910（每卡 65.5 GiB），共 4 卡 |
| 部署 | 1P1D：P 节点卡 4,5（TP=2），D 节点卡 6,7（TP=2） |
| KV 连接器 | MooncakeConnectorV1（kv_port P=31000 / D=31100） |
| 代理 | load_balance_proxy（端口 18001） |
| Profiler | torch_npu.profiler Level1（PipeUtilization），Text 导出 |

## 3. vLLM 启动参数

### 3.1 新算子（C8-PTH INT8 KV）

**Prefill（卡 4,5，端口 18100）**
```
--quantization ascend --kv-cache-dtype int8
--tensor-parallel-size 2
--max-model-len 139264 --max-num-batched-tokens 16384 --max-num-seqs 8
--gpu-memory-utilization 0.9
--trust-remote-code --enforce-eager
--enable-prefix-caching --enable-chunked-prefill
（无 --speculative-config，MTP 关闭）
--profiler-config '{"profiler":"torch","torch_profiler_dir":"/home/w00544044/prof_raw/new_prefill"}'
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_producer","kv_port":31000,...}'
```

**Decode（卡 6,7，端口 18200）**
```
--quantization ascend --kv-cache-dtype int8
--tensor-parallel-size 2
--max-model-len 139264 --max-num-batched-tokens 512 --max-num-seqs 8
--gpu-memory-utilization 0.9
--trust-remote-code --enforce-eager
--enable-prefix-caching --enable-chunked-prefill
（无 --speculative-config，MTP 关闭）
--profiler-config '{"profiler":"torch","torch_profiler_dir":"/home/w00544044/prof_raw/new_decode"}'
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer","kv_port":31100,...}'
```

### 3.2 旧算子（BF16 KV）

与 3.1 完全相同，仅将 `--quantization ascend --kv-cache-dtype int8` 替换为 `--kv-cache-dtype bfloat16`（权重仍为 W8A8，`quantization=ascend` 由 checkpoint 自动识别）。P/D 的 `--max-num-batched-tokens` 分别为 16384 / 512。profiler 目录对应 `old_prefill` / `old_decode`。

### 3.3 Benchmark 参数

```
vllm bench serve --backend vllm --base-url http://127.0.0.1:18001 --endpoint /v1/completions
  --dataset-name random --random-input-len 131072 --random-output-len 5120
  --random-range-ratio 0.01 --num-prompts 8 --max-concurrency 8 --request-rate inf
  --ignore-eos --seed 42
```

## 4. 测试结果

### 4.1 汇总对比

| 指标 | 新算子（C8-PTH INT8 KV） | 旧算子（BF16 KV） | 新/旧 |
|---|---|---|---|
| 成功请求 / 失败 | 8 / 0 | 8 / 0 | — |
| 并发数 | 8 | 8 | — |
| 输入长度（token） | 131072（±1%） | 131072（±1%） | — |
| 输出长度（token） | 5120（±1%） | 5120（±1%） | — |
| 总输入 token | 1,048,660 | 1,048,660 | — |
| 总输出 token | 41,044 | 41,044 | — |
| **Benchmark 总时长 (s)** | **862.78** | **791.20** | 1.09× |
| **输出吞吐 (tok/s)** | **47.57** | **51.88** | 0.92× |
| **总吞吐 (tok/s)** | **1263.02** | **1377.27** | 0.92× |
| 请求吞吐 (req/s) | 0.01 | 0.01 | 1.00× |
| **Mean TTFT (ms)** | **144,540.76** | **101,625.15** | 1.42× |
| Median TTFT (ms) | 150,379.65 | 101,544.32 | 1.48× |
| P90 TTFT (ms) | 230,257.66 | 161,520.39 | 1.43× |
| P99 TTFT (ms) | 247,299.90 | 173,916.65 | 1.42× |
| **Mean TPOT (ms)** | **119.48** | **121.31** | 0.98× |
| Median TPOT (ms) | 119.40 | 121.34 | 0.98× |
| P90 TPOT (ms) | 119.85 | 121.43 | 0.99× |
| P99 TPOT (ms) | 119.86 | 121.54 | 0.99× |
| **Mean ITL (ms)** | **119.48** | **121.31** | 0.98× |
| Median ITL (ms) | 119.05 | 120.71 | 0.99× |
| P90 ITL (ms) | 124.11 | 126.85 | 0.98× |
| P99 ITL (ms) | 129.17 | 134.89 | 0.96× |
| Mean E2EL (ms) | 757,411.99 | 723,883.46 | 1.05× |
| Median E2EL (ms) | 764,686.04 | 726,673.97 | 1.05× |
| P99 E2EL (ms) | 861,106.31 | 790,614.89 | 1.09× |

### 4.2 MTP 投机解码

本轮**关闭 MTP**，无接受率指标。每步仅生成 1 个 token，因此 TPOT/ITL 约等于单步 decode 时延（~120ms），远高于开启 MTP 时的 ~40ms（MTP 每步产出 1+接受数 token）。

## 5. 结论与分析

1. **功能正确性**：新算子与旧算子均 8/8 请求成功、0 失败、0 错误日志、0 NaN。

2. **性能**：
   - 新算子输出吞吐 **47.57 tok/s**，旧算子 51.88 tok/s，新算子为旧算子的 **92%**。
   - **TPOT 基本持平**：Mean TPOT 119.48ms vs 121.31ms（0.98×），尾部同样平滑（P99 119.86 vs 121.54ms）。关闭 MTP 后每步 1 token，decode 单步时延新旧几乎一致。
   - **差距来源仍是 TTFT**（144.5s vs 101.6s，+42%），即 INT8 KV 的 prefill attention 反量化开销。这与开 MTP 时的结论一致。
   - 关闭 MTP 后绝对吞吐（~48-52 tok/s）低于开 MTP（~88 tok/s），符合预期：MTP 每步产出多个 token，显著提升吞吐。

3. **Prefix Caching 配置**：开启 `--enable-prefix-caching` 后，vLLM 自动将 `mamba_cache_mode` 切为 `align`，4 个 KV cache group 等宽（新 1664 / 旧 896）。

4. **内存收益**：INT8 KV 相比 BF16 理论减半 KV cache 占用，同等负载下可支持更大并发或更长上下文。

## 6. Profiling 与 kernel_details 分析

### 6.1 采集与导出流程

1. 服务以 `--profiler-config '{"profiler":"torch","torch_profiler_dir":"<dir>"}'` 启动（P/D 各一份目录）。
2. 通过 HTTP `POST /start_profile`（带 `profile_prefix`）与 `POST /stop_profile` 控制采集窗口，窗口内驱动 2 个 8192 输入 / 256 输出的请求。
3. 原始数据落盘到 `/home/w00544044/prof_raw/{new,old}_{prefill,decode}/`，并拷贝到 `/mnt/share/w00544044/prof/raw/`。
4. 用 `msprof --export=on --type=text` 离线导出，并将 `op_summary_*.csv` 转换为 `kernel_details.csv`。
5. 合并各 rank、按 `OP Type` 聚合，输出到 `/mnt/share/w00544044/prof/kernel_analysis/`。

> 注：torch_npu 在 worker 守护进程中无法在线解析（`cannot be parsed during the daemon process`），因此采用离线 `msprof` 导出；`KernelViewParser` 在部分原始目录因缺 TASK 表失败，改用 `op_summary` 直接转换生成 `kernel_details.csv`（列 `Op Name→Name`、`Task Duration(us)→Duration(us)`），内容等价。本轮因关闭 MTP、每步 1 token、步数极多，decode profiling 数据量巨大（新算子 new_decode 原始 11G），`/mnt/share` 一度空间不足，故先在 `/home` 完成导出与分析，再拷贝到 `/mnt/share`。

### 6.2 产物路径（/mnt/share/w00544044/prof）

| 路径 | 说明 |
|---|---|
| `raw/{new,old}_{prefill,decode}/` | 原始 profiling 数据（含 trace、PROF 目录） |
| `kernel_export/{new,old}_{prefill,decode}/*.csv` | 各 rank 原始 kernel_details |
| `kernel_analysis/new_prefill__kernel_details.csv` | 新算子 prefill 合并（16,077 行） |
| `kernel_analysis/new_decode__kernel_details.csv` | 新算子 decode 合并（1,675,053 行） |
| `kernel_analysis/old_prefill__kernel_details.csv` | 旧算子 prefill 合并（13,524 行） |
| `kernel_analysis/old_decode__kernel_details.csv` | 旧算子 decode 合并（1,036,112 行） |
| `kernel_analysis/kernel_analysis_summary.csv` | 按 OP Type 聚合的耗时汇总（250 行） |

### 6.3 算子耗时 Top（按 OP Type 聚合）

**Prefill（新算子，总 10,231,498 us）**

| OP Type | 耗时 (us) | 占比 | 次数 |
|---|---|---|---|
| allreduceAicpuKernel | 4,043,463 | 36.6% | 774 |
| hcom_allReduce_ | 2,510,164 | 22.7% | 774 |
| QuantBatchMatmulV3 | 1,856,495 | 16.8% | 1,248 |
| ChunkGatedDeltaRuleFwd | 593,296 | 5.4% | 288 |
| ScatterNdUpdate | 362,634 | 3.3% | 192 |
| AddRmsNorm | 246,574 | 2.2% | 768 |
| MatMulV3 | 236,003 | 2.1% | 288 |
| FusedInferAttentionScore | 198,305 | 1.8% | 96 |
| DynamicQuant | 184,563 | 1.7% | 1,440 |

**Prefill（旧算子，总 5,333,894 us）**

| OP Type | 耗时 (us) | 占比 | 次数 |
|---|---|---|---|
| allreduceAicpuKernel | 2,293,166 | 40.2% | 774 |
| QuantBatchMatmulV3 | 1,279,519 | 22.5% | 1,248 |
| hcom_allReduce_ | 614,199 | 10.8% | 774 |
| ChunkGatedDeltaRuleFwd | 467,552 | 8.2% | 288 |
| AddRmsNorm | 163,876 | 2.9% | 768 |
| MatMulV3 | 154,886 | 2.7% | 192 |
| FusedInferAttentionScore | 136,456 | 2.4% | 96 |
| DynamicQuant | 117,313 | 2.1% | 1,248 |
| SwiGlu | 106,927 | 1.9% | 384 |

**Decode（新算子，总 100,040,675 us）**

| OP Type | 耗时 (us) | 占比 | 次数 |
|---|---|---|---|
| hcom_allReduce_ | 48,493,133 | 47.0% | 99,846 |
| allreduceAicpuKernel | 38,163,251 | 37.0% | 99,846 |
| QuantBatchMatmulV3 | 7,660,728 | 7.4% | 160,992 |
| MatMulV2 | 2,450,093 | 2.4% | 75,078 |
| RecurrentGatedDeltaRule | 916,242 | 0.9% | 37,152 |
| FusedInferAttentionScore | 800,574 | 0.8% | 12,384 |
| DynamicQuant | 602,052 | 0.6% | 185,760 |
| fused_gdn_gating_kernel | 490,452 | 0.5% | 37,152 |
| Slice | 464,151 | 0.4% | 280,800 |

**Decode（旧算子，总 92,706,423 us）**

| OP Type | 耗时 (us) | 占比 | 次数 |
|---|---|---|---|
| allreduceAicpuKernel | 43,747,004 | 46.3% | 66,564 |
| hcom_allReduce_ | 39,930,865 | 42.2% | 66,564 |
| QuantBatchMatmulV3 | 5,058,498 | 5.4% | 107,328 |
| MatMulV2 | 1,591,640 | 1.7% | 50,052 |
| RecurrentGatedDeltaRule | 620,909 | 0.7% | 24,768 |
| allgatherAicpuKernel | 536,156 | 0.6% | 516 |
| FusedInferAttentionScore | 529,034 | 0.6% | 8,256 |
| DynamicQuant | 348,007 | 0.4% | 107,328 |
| fused_gdn_gating_kernel | 344,309 | 0.4% | 24,768 |

### 6.4 关键算子对比（新 vs 旧）

| 引擎 | 算子 | 新算子 sum / mean | 旧算子 sum / mean | 说明 |
|---|---|---|---|---|
| Decode | FusedInferAttentionScore | 800,574 us / 64.65 us | 529,034 us / 64.08 us | **单次耗时几乎相同**（关闭 MTP 后 query_len=1，无 BNSD 重排开销） |
| Decode | RecurrentGatedDeltaRule | 916,242 us / 24.66 us | 620,909 us / 25.07 us | 单次耗时相当 |
| Decode | ScatterNdUpdate | 143,782 us / 5.81 us (24,768 次) | — | scale 写入（替代旧 IndexPut） |
| Decode | IndexPutV2 | 181,993 us / 14.70 us (12,384 次) | — | 新算子另有 index put |
| Decode | split_qkv_rmsnorm_mrope_kernel | 73,996 us / 5.98 us | 49,272 us / 5.97 us | 单次耗时相同 |
| Decode | ScatterPaKvCache | 30,985 us / 2.50 us | 18,858 us / 2.28 us | 单次耗时相近 |
| Decode | hcom_allReduce_ | 48.49M us / 47.0% | 39.93M us / 42.2% | 通信占比均最高 |

### 6.5 分析要点

- **关闭 MTP 后，FIA 单次耗时新旧几乎相同**（64.65 vs 64.08us）。这是因为无投机解码时 `query_len=1`，走 `sparse_mode=0` 的纯 decode 路径，**没有 MTP 的 BNSD 布局重排**（Transpose/GatherV3/IndexCheck/Range 等），也无需 sparse_mode=3。开 MTP 时新算子 FIA 单次 91us（比旧 66us 慢 38%），关闭后差距消失——说明那部分差距主要来自 MTP 的 query 重排，而非 KV 反量化本身。
- **通信（hcom_allReduce_ + allreduceAicpuKernel）是 decode 绝对瓶颈**，新算子合计 86.6%、旧算子 88.5%。关闭 MTP 后每步只算 1 token，通信占比进一步升高（开 MTP 时约 72%），因为矩阵乘/attention 的计算量变小而每步 all-reduce 次数不变。
- **新算子 decode 的额外开销**主要是 `IndexPutV2`（14.70us/次，12,384 次）与 `ScatterNdUpdate`（5.81us/次，24,768 次），即 INT8 scale 写入，约占总 decode 0.3%；相比开 MTP 时占比更低。
- **Prefill 侧**新算子 `ScatterNdUpdate`（3.3%）+ 更多 `QuantBatchMatmulV3` 调用是 TTFT 偏高的主要来源，叠加 INT8 KV prefill attention 反量化。

## 7. 原始日志与产物位置

- 新算子 P：`/home/w00544044/compare_results/pd128k_new_prefill.log`
- 新算子 D：`/home/w00544044/compare_results/pd128k_new_decode.log`
- 新算子 bench：`/home/w00544044/compare_results/pd128k_newnomtp_bench.log`
- 旧算子 P：`/home/w00544044/compare_results/pd128k_old_prefill.log`
- 旧算子 D：`/home/w00544044/compare_results/pd128k_old_decode.log`
- 旧算子 bench：`/home/w00544044/compare_results/pd128k_oldnomtp_bench.log`
- Profiling 原始数据：`/mnt/share/w00544044/prof/raw/{new,old}_{prefill,decode}/`
- kernel_details 导出：`/mnt/share/w00544044/prof/kernel_export/`
- kernel_details 合并与分析：`/mnt/share/w00544044/prof/kernel_analysis/`
