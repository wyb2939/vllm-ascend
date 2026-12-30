# 方案 B 可行性分析报告：让 int8 C8-PTH KV 内存低于 bf16 的两条路径

- **日期**：2026-12-26
- **背景**：12-24/25 已证明，混合 Mamba 模型（Qwen3.6-27B：48 层 GDN/Mamba + 16 层 full-attn）下，int8 C8-PTH 的 KV 每 token 恒高于 bf16（48KB vs 38KB），最优 block（768）也只到 14.27x < bf16 15.22x。根因是 `_get_native_pool_bytes_per_block` 的 **additive 计费**：int8 attention 走私有池、与 mamba **相加**（attn + mamba），而 bf16 走 overlay（取 max，mamba 被 attention 别名覆盖"免费"）。本报告评估"方案 B"——即从代码/布局层消除 additive 或缩小 mamba 态——在 **A2/A3（Ascend910）** 上的可行性。
- **调查方式**：源码级阅读（vLLM 0.35.0 + vllm-ascend），两路独立核查（attention 布局路径、mamba 量化路径）。
- **环境**：`arch22` = A2/A3（本机即 arch22，**不是比 A3 更高的架构**）；A5（更高代）不支持 C8-PTH antiquant 能力。

---

## 结论先行

**方案 B 的两条子路径在 A2/A3 上均物理不可行。**

| 子路径 | 目标 | 是否可行 | 一句话原因 |
|---|---|---|---|
| **B2：让 int8 attention 与 mamba 叠加（消除 additive）** | 计费从 `attn+mamba` 改为 `max(attn, mamba)` | **不可行** | C8-PTH 的 FIA **decode**（antiquant mode 5）硬要求 K/V 为 section-major 连续段（`stride[0]=per-block payload`），page-pitch/block-outer 布局必报 **561002**；arch22 无更高 arch 可绕 |
| **B1：把 mamba 态量化到 int8/fp8（省一半）** | mamba 13.57MB/block → ~6.8MB，使 `attn+mamba < bf16` | **不可行** | `MambaDType` 只允许 `auto/float32/float16/bfloat16`；decode 主算子 `npu_recurrent_gated_delta_rule` 是**闭源 CANN C kernel**，仅吃 fp32/bf16/fp16；int8/fp8 全链路零支撑，工程量数人月且精度风险高 |

**因此，在不改 CANN 算子 / 不改 checkpoint 量化契约的前提下，"int8 内存 < bf16" 达不到。patch6（自适应 block，14.27x）已是配置层能做到的上限。** 唯一理论突破口是硬件/算子层等 CANN 放开 arch22 的 page-pitch paged-int8 antiquant，或改 checkpoint 走 QFA 后端（见 §4）。

---

## 1. 方案 B2：让 int8 attention 与 mamba 叠加 —— 为什么不可能

### 1.1 additive 计费的确切来源
`vllm_ascend/core/kv_cache_config_builder.py:420-431`：

```python
if _is_c8_pth_hybrid_groups(kv_cache_groups) and is_c8_pth_kv_quant(vllm_config):
    attn_cost = mamba_cost = 0
    for group in kv_cache_groups:
        if isinstance(_group_first_spec(group), (MambaSpec, LegacyMambaSpec)):
            group_cost = sum(layer.page_size_bytes for layer in _group_layer_specs(group))
            mamba_cost = max(mamba_cost, group_cost)
        else:
            group_cost = sum(layer.unpadded_page_size_bytes for layer in _group_layer_specs(group))
            attn_cost += group_cost
    return attn_cost + mamba_cost          # ← additive：相加，不是 max
```

对比 bf16 走 upstream `_get_kv_cache_bytes_per_block`（`vllm/v1/core/kv_cache_planning.py:420-440`）的 **overlay**：

```python
def _get_kv_cache_bytes_per_block(kv_cache_groups, layout):
    if not layout.is_block_outermost:
        return max(sum(_get_layer_block_stride(spec) ...) for group in kv_cache_groups)
    bytes_per_block = max(group.page_size_bytes for group in kv_cache_groups)  # ← overlay：取 max
    ...
```

overlay 的前提是 `vllm_ascend/worker/v2/attn_utils.py:1138-1147` 那段注释所述的 **block-outer packing**：池从 byte 0 别名，block b 在 `b * bytes_per_block` 寻址，各 group 的页叠加在同一 tile。bf16 的 attention 与 mamba 都按 page-pitch 寻址，能共享 tile。

### 1.2 C8-PTH 为什么不能进这个 overlay
`vllm_ascend/worker/v2/attn_utils.py:1138-1165`（C8-PTH 私有池分支的注释原文）：

> The pool aliases every group from byte 0 (block-outer packing) and addresses block b at `b * bytes_per_block`, while the C8 section-major layout places block b's K at `b * kernel_payload` with K/V/scales as whole contiguous runs. The two coordinate systems interleave: full-attn KV pages land inside mamba conv/ssm state tiles and **corrupt the recurrent states** (intermittent garbage from the second chunk on).

即：C8-PTH 是 **section-major**（`[K-all | V-all | K_scale-all | V_scale-all]`，每段跨**所有** kernel block 连续），与 block-outer overlay 的坐标系统**物理互斥**。强行叠加会与 mamba conv/ssm state tile 交错，腐蚀 recurrent state。

### 1.3 硬约束：FIA decode 的 561002
`vllm_ascend/attention/attention_c8_pth.py:34-45, 135-142`（文件头 + `c8_pth_cache_views_for_spec` 的 docstring）：

> …the FIA tiling path behind `_npu_fused_infer_attention_score_get_max_workspace` **rejects `stride[0] != per-block payload` with 561002** "Non-contiguous cache is supported only by the arch22 regular FAInfer or D512 MLA PA routes"… the per-page-interleaved (`stride[0] = whole-page pitch`) layout [is rejected] with 561002.

`vllm_ascend/attention/attention_v1.py:2052-2065`（`_pth_kv_cache_view`）：

```python
# FIA's paged INT8 (C8A16) cache layout is (blocks, block_size, H*D) …
# The section-major raw allocation makes each of K/V one contiguous run,
# so this view is contiguous — required by the FIA tiling path …
# (a per-page-interleaved stride[0] = page-pitch layout is rejected with
#  561002 during graph capture).
num_blocks, block_size, _, _ = self.key_cache.shape
key = self.key_cache.view(num_blocks, block_size, -1)   # ← 依赖连续，stride[0]=payload
```

**关键区分：prefill vs decode。**
- **prefill**（`_forward_pth_chunked_prefill`，attention_v1.py:2526）走 `_dequant_paged_kv_to_dense_triton`：按 block_table 逐页 gather int8 + scale、反量化成 **dense bf16**，再走 **TND float-KV FIA**（`antiquant_mode=0`，attention_v1.py:1771-1773/1819-1821）。**prefill 不直接读 paged 布局**，任意 layout 都能 gather——这一半不要求 section-major。
- **decode**（`_forward_pth_decode_bnsd`，attention_v1.py:2265，`antiquant_mode=5`，2258-2260）**直接读 paged K/V + paged scale**，是 BNSD antiquant mode 5，**这里才强制 section-major**，且 graph-capture 期 `get_max_workspace`（attention_v1.py:2753/784/857）以 561002 否决 page-pitch。

**"decode 用 page-strided 视图"能不能绕？不能。** decode 的 mode 5 是 kernel 内反量化、直接读 paged cache，必须满足 FIA tiling 的 workspace 契约；page-pitch 正是被 561002 拒的形态。唯一绕法是 decode 也改 dequant-to-dense——等于放弃 antiquant mode 5 的 kernel 内反量化，每步逐页反量化全历史 KV，性能崩塌且 dense buffer 内存线性涨，违背省内存初衷。

### 1.4 arch22 不是"更高架构可绕"
`vllm_ascend/device/hardware_profile.py`：`arch22` 即 A2/A3（910B/910C 一代）的算子代号（`hardware_profile.py:83` "A3 (arch22) uses the INT8 W8A8 layout"）。`FIA_ANTIQ_PER_TOKEN_HEAD` 能力注释为 **A2/A3 only**、属 `_STANDARD_CAPABILITIES`，A5 profile 不含。**本机（A2/A3）= arch22，没有更高 arch 可用**；FIA 报错里说的"arch22 regular FAInfer 路由"是另一套输入契约（见下 QFA），C8A16 antiquant mode 5 的 paged int8 仍走 section-major 的 tiling 路径。

**B2 结论：不可行。additive 是 C8-PTH 在 arch22 上的结构性必然。**

---

## 2. 方案 B1：把 mamba 态量化到 int8/fp8 —— 为什么不可能

### 2.1 内存主导项确认（算术收益成立，但路径不存在）
`MambaSpec`（`vllm/v1/kv_cache_interface.py:551-587`）：
- temporal(ssm) state：`(num_v_heads//tp, head_v_dim, head_k_dim)` = `(48,128,128)` = 786432 elems
- conv state：`(10240, 3)` = 30720 elems
- 合计 817152 elems ≈ 817KB raw/层/block，**temporal 占 96%**。把它从 2 字节（bf16）降到 1 字节（int8/fp8）确实能让 mamba ~13.57MB/block 减半到 ~6.8MB，则 int8 total `9.05 + 6.8 = 15.85MB < bf16 17.83MB`，int8 反超——**算术成立**。

### 2.2 CLI/配置层：根本没有 int8/fp8 选项
`vllm/config/cache.py:176`：
```python
MambaDType = Literal["auto", "float32", "float16", "bfloat16"]
```
`--mamba-ssm-cache-dtype` / `--mamba-cache-dtype` 的 choices 即此 Literal，传入 `int8`/`fp8` 直接 `ValueError`。**float16 虽可选，但 2 字节不省内存**（且 SSM 持续累加，fp16 动态范围窄，比 bf16 更易不稳）。

### 2.3 Kernel 层：decode 主算子闭源、硬编码 dtype
- **decode**：`recurrent_gated_delta_rule` 来自 `fla_npu.ops.ascendc`（CANN 预编译 C 算子，`vllm_ascend/attention/gdn.py:22-26`），Python 层无 dtype 白名单，约束在闭源 C kernel 内。
- **prefill chunk**：`vllm_ascend/attention/gdn.py:514-516`
  ```python
  # The fused op only supports a bfloat16 initial_state …
  initial_state = initial_state.to(torch.bfloat16).contiguous()
  ```
- **上游 fused 白名单**：`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:147`
  ```python
  FUSED_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)   # 无 int8/fp8
  ```
- **写回**按 `ssm_state.dtype` cast（`gdn.py:1272,1293,1350`），所以 fp16/bf16 存储能正确写回，但 int8 无 scale 槽位、无 kernel 支持。全仓搜 int8/fp8 量化 mamba **零命中**。

### 2.4 要打通 int8/fp8 mamba 的工程量
| 层 | 文件 | 工作 |
|---|---|---|
| CLI/配置 | `config/cache.py:176` | 扩 `MambaDType`，fp8 还需分 e4m3/e5m2 + scale 语义 |
| dtype 计算 | `mamba_utils.py:95-105` | 支持 1 字节 + 配套 scale 张量 |
| 存储/规划 | `kv_cache_interface.py:551-587` `MambaSpec` | int8 需额外 scale buffer，page 规划/索引全改 |
| **decode kernel** | 闭源 `npu_recurrent_gated_delta_rule` | **最大难点**：CANN C kernel 需支持 int8 反量化，Python 改不动 |
| prefill chunk | `gdn.py:516/1350` | chunk kernel bf16-only，需 gather 反量化 + 写回量化 |
| PD 传输 | mooncake connector | 1 字节布局 + scale，block_size_scale/page 对齐全套重验 |
| 精度 | 全链路 | SSM 持续累加对 int8 极敏感，需 scale 校准 + rounding |

**工作量：数人月；且 int8 精度风险高。** 不建议作为短期方案。

**B1 结论：不可行（全链路无支撑，主算子闭源）。**

---

## 3. 为什么 patch6 已是配置层上限

12-25 实测（patch5+patch6）：int8 `964,548 tokens / 14.27x`，bf16 `1,028,931 / 15.22x`。
- additive 结构下 `per_block_int8 = attn_int8 + mamba = 17×532480/512token... ≈ 9.05MB + 13.57MB`；`per_block_bf16 = max(attn_bf16, mamba) = max(17.83, 13.57) = 17.83MB`。mamba(bf16, 13.57MB) 在 bf16 里被 attention 覆盖"免费"，在 int8 里却全价相加。
- 每 token：`bf16 = max(34.0, 25.9) = 34.0KB`；`int8 = 17.0 + 25.9 = 42.9KB`（理论），即便理想 overlay 也只能到 `max(17.0, 25.9) = 25.9KB`——**但 B2 证明 overlay 物理不可得**。
- patch6 把 block 从最差档 512 换到 768，把固定的 mamba 成本摊到更多 token，int8 12.00x→14.27x；再增大 block 因 padding 与 num_blocks 非单调而回落。**14.27x 是"mamba 全价 + 无 overlay"下的几何最优。**

---

## 4. 唯一剩余的现实路径（均超出配置层）

1. **【推荐关注】等 CANN 在 arch22 放开 page-pitch paged-int8 antiquant**：让 FIA 的 C8A16 antiquant 接受 `stride[0]=page-pitch`（即报错提示中"arch22 regular FAInfer"对 paged int8 也放开）。放开后，B2 的 overlay 即可实现：int8 attention 与 mamba 共享 tile、计费改 max，int8 每 token 降到 `max(17.0, 25.9)=25.9KB`，**真正低于 bf16 的 34.0KB**。这是唯一能"int8 < bf16"且不改精度/不缩 mamba 的路径，但依赖外部算子升级，非本仓库可解。
2. **改 checkpoint 走 QFA 后端（`attention_int8_gqa.py`，quant_mode=12）**：该后端用 **page-pitch strided view**（`make_page_strided_cache_view`，`worker/utils.py:364-381`）+ `flashinfer.quant_flash_attn`，**天然 block-outer 兼容**，可走 overlay。但需：checkpoint 是 `QK_INT8_DYNAMIC_V_INT8` 量化契约（K per-token-head dynamic、V static per-head），`head_size%32==0` 且 KV 头/片段 pow2，不支持 sliding window；且要**新增 QFA 的 hybrid overlay 计费分支**并把 QFA 从私有 alloc 改走 hybrid backing（当前 `attn_utils.py:1336-1338` 私有、builder 无 overlay 分支）。代价是量化契约变化、需重标定精度。
3. **缩 mamba 态 = B1**：见 §2，不可行。
4. **接受现状**：int8 在本 hybrid 配置下容量上限 ≈14.3x，吞吐/时延全面落后 bf16（12-25：吞吐低 45.8%、TTFT 高 86.1%）。**该 workload 选 bf16。**

---

## 5. 证据索引（文件:行号）

| 结论 | 证据 |
|---|---|
| additive 计费 | `vllm_ascend/core/kv_cache_config_builder.py:420-431` |
| bf16 overlay/max | `vllm/v1/core/kv_cache_planning.py:420-440` |
| C8 私有池 + 坐标互斥注释 | `vllm_ascend/worker/v2/attn_utils.py:1138-1165` |
| FIA 561002 / section-major 硬约束 | `vllm_ascend/attention/attention_c8_pth.py:34-45, 135-142`；`attention_v1.py:2052-2065` |
| decode = mode 5 直读 paged | `attention_v1.py:2258-2265`（`antiquant_mode=5`） |
| prefill = dequant-to-dense（不读 paged） | `attention_v1.py:2526`（`_forward_pth_chunked_prefill`） |
| arch22 = A2/A3，非更高 arch | `vllm_ascend/device/hardware_profile.py:83, 133-134, 412-418` |
| MambaDType 无 int8/fp8 | `vllm/config/cache.py:176` |
| mamba 白名单 fp32/bf16/fp16 | `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:147` |
| decode 算子闭源、prefill 仅 bf16 initial_state | `vllm_ascend/attention/gdn.py:22-26, 514-516` |
| QFA 走 page-strided、可 overlay（替代） | `vllm_ascend/attention/attention_int8_gqa.py`；`worker/utils.py:364-381` |
| 910 激活标准版 mamba patch、page 规划随 dtype 字节数变 | `vllm_ascend/patch/platform/patch_mamba_config.py`；`vllm/patch/platform/__init__.py:25-29` |

---

## 6. 一句话总结

**方案 B 的"叠加消除 additive"（B2）与"量化 mamba 态"（B1）在 Ascend910（arch22=A2/A3）上均物理不可行**：B2 被 FIA decode 的 section-major 硬约束（561002）否死，B1 被闭源 CANN decode 算子与全链路无 int8/fp8 支撑否死。**patch6 的自适应 block（14.27x）已是配置层上限；要让 int8 真正 < bf16，唯二等外部条件——CANN 放开 arch22 page-pitch paged-int8 antiquant，或改 checkpoint 走 QFA 后端（page-strided、可 overlay，但需重标定精度）。**
