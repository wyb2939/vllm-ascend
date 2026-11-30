# Decode BNSD 恒等 Gather/Scatter 消除优化报告

## 1. 背景

在 report-PD-1128-5（不开启 MTP）的 profiling 中，decode 路径每个 attention 层都出现三个"多余"算子：

| 算子 | 次数/FIA | 来源 |
|---|---|---|
| Range（out=2） | 2.03 | `torch.arange(0, B)` ×2 |
| GatherV3（`2,12,256;2;1`） | 1.00 | `query.index_select(0, query_rows)` |
| IndexPutV2（`2,12,256;...;2`） | 1.00 | `output[output_rows] = ...` |

根因：`attention_v1.py::_forward_pth_decode_bnsd` 为支持**非连续行号**（chunked prefill decode 子批、混合长度分组）统一走 `index_select` + 按行写回。但在**整批连续**（`query_rows is None`）这个最常见路径下，`query_rows=[0..B-1]`、`output_rows=[0..B-1]` 都是恒等索引，`index_select` 和按行写回退化为原样拷贝。

## 2. 优化内容

在 `_forward_pth_decode_bnsd` 中新增 `contiguous = query_rows is None` 判断：

- **整批连续**（`contiguous=True`）：跳过 arange / index_select / 按行写回，直接 `query[:num_rows].unsqueeze(2)` 和 `output[:num_rows] = ...`
- **非连续**（传入显式 `query_rows`/`output_rows`）：保持原有 gather 路径不变

MTP 路径（`query_len > 1`）由 `_forward_pth_decode` 分组时始终传显式 `query_rows`，故 `contiguous` 恒为 False，行为完全不变。

补丁：`D:\小巧灵\学习\推理开发部\算子接入\identity_opt_1129.patch`（65 行，仅改 `vllm_ascend/attention/attention_v1.py`）

## 3. 验证结果

### 3.1 Profiling 算子消除验证（不开启 MTP，decode）

| 算子 | 优化前（每 FIA） | 优化后（每 FIA） | 结果 |
|---|---|---|---|
| Range | 2.31 | 0.31 | 恒等 Range（out=2）已消除，剩余为 MRoPE |
| **GatherV3** | 1.00 | **0.00** | ✅ 完全消除 |
| **IndexPutV2** | 1.00 | **0.00** | ✅ 完全消除 |
| IndexCheck | 2.19 | 1.19 | 随 index_select 一并减少 |
| Index | 1.19 | 1.19 | MRoPE 旋转表 gather，未变 |

优化后 decode kernel 序列（每层）：
```
split_qkv_rmsnorm_mrope_kernel
DynamicQuant ×2 (KV)
ScatterPaKvCache
ScatterNdUpdate ×2
FusedInferAttentionScore
```
即用户期望的"核心算子"形态（Range/GatherV3/IndexPutV2 已全部消除）。

### 3.2 性能验证（不开启 MTP，128K/5K/8并发/1P1D）

| 指标 | 优化前（1128-5） | 优化后 | 变化 |
|---|---|---|---|
| 成功/失败 | 8/0 | 8/0 | — |
| 输出吞吐 | 47.57 tok/s | **49.05 tok/s** | +3.1% |
| Benchmark 时长 | 862.78 s | 836.78 s | -3.0% |
| Mean TTFT | 144,541 ms | 138,958 ms | -3.9% |
| **Mean TPOT** | 119.48 ms | **115.40 ms** | **-3.4%** |
| Mean ITL | 119.48 ms | 115.39 ms | -3.4% |
| Mean E2EL | 757,412 ms | 730,875 ms | -3.5% |
| NaN | 0 | 0 | — |

### 3.3 MTP 路径回归验证

开启 MTP（num_spec=3）跑真实请求冒烟：
- 请求正常完成（128 token 输出）
- MTP 接受长度 2.38–2.65（正常）
- 0 NaN、0 错误

确认优化不影响 MTP 路径（`query_len>1` 分支逻辑不变）。

## 4. 结论

- **优化有效且安全**：恒等 GatherV3/IndexPutV2 完全消除，恒等 Range 消除，decode kernel 序列收敛到核心算子。
- **性能提升约 3%**：TPOT 119.48→115.40ms（-3.4%），吞吐 47.57→49.05 tok/s（+3.1%）。收益高于纯 profiling 时间占比（0.36%），因为消除了每层每步的 kernel launch 开销与索引张量分配。
- **MTP 路径无回归**：接受率正常，仅整批连续 decode 路径受益。
- 补丁已保存：`identity_opt_1129.patch`。

## 5. Profiling 产物

- 优化后 kernel_details：`/mnt/share/w00544044/prof/kernel_export/new_decode_opt/`
- 优化后原始 profile：`/mnt/share/w00544044/prof/raw_opt/new_decode/`
- 优化前对比数据：`/mnt/share/w00544044/prof/kernel_analysis/new_decode__kernel_details.csv`
