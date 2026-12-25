# int8(C8-PTH) vs bf16 KV Cache 内存分析：为什么混合 Mamba 模型下 int8 反而更耗内存

- **日期**：2026-12-24 / 25
- **数据来源**：`log-24-2` 第七轮压测日志 + 本轮 6 组受控启动实测（同权重、同 37.17 GiB KV 预算，仅改 `--kv-cache-dtype` 与 block size）
- **模型**：Qwen3.5-27B（48 层 GDN/Mamba + 16 层 full-attn；head_dim=256，num_kv_heads=4，TP=2 → 每 rank 2 个 KV head；MTP 1 层 draft → full-attn 计 17 层）
- **关键前提**：两端 `--mamba-ssm-cache-dtype bfloat16`（mamba 状态缓存两端都是 bf16）

---

## 1. 现象：int8 反而更耗内存

同 37.17 GiB KV 预算，日志实测：

| dtype | block | num_blocks | KV 容量(tokens) | 并发 | 每 token | torch reserved |
|---|---|---|---|---|---|---|
| **int8** | 512（当前硬编码） | 1764 | 811,008 | 12.00x | **48.06 KB** | 54.34 GiB |
| **bf16** | 512 | 2238 | 1,028,931 | 15.22x | 37.88 KB | **52.94 GiB** |

**int8 每 token 反而比 bf16 高 27%，整机多占 1.4 GiB**，与「int8 应更省」的直觉相反。

---

## 2. 根因：两条计费路径不同（受控启动 DBGPOOL 实测）

启动时抓取真实分组字节（`_get_native_pool_bytes_per_block`）：

**int8（C8-PTH）** —— attention 与 mamba **不能叠加**，走**相加（additive）**计费：
```
g0 FullAttentionSpec  nlay=17  page=532480   (512 token × 1040 B/token)
g1/g2/g3 LegacyMambaSpec nlay=16 page=847872  (每层 mamba 态页)
```
`per_block = 17×532480 + 16×847872 = 22,618,112 B ≈ 22.62 MB` → 37.17GiB/22.62MB = **1764 blocks** ✓

**bf16** —— 走 upstream **叠加（overlay / max）**计费（attention 与 mamba 别名同一 tile）：
```
g0 FullAttentionSpec  nlay=17  page=1048576
g1/g2/g3 LegacyMambaSpec nlay=16 page=1048576
```
`per_block = max(17×1048576, 16×1048576) = 17,825,792 B ≈ 17.83 MB` → **2238 blocks** ✓

### 为什么会这样
- **C8-PTH int8 的 attention 必须私有池**：FIA 的 tiling 走 section-major 布局（`[K|V|K_scale|V_scale]` 各为整段连续），与 mamba 的 block-outer tile 叠加会发生坐标交错、破坏 recurrent state（源码注释 `_allocate_kv_cache` 明确）。因此 attention 单独分配，计费时**与 mamba 相加**。
- **bf16 可叠加**：attention 与 mamba 都按 page-pitch 寻址，共用同一 backing tile，一个 block 只付 `max(各 group page)`。

### 决定性事实：mamba 是共同且主导的成本
mamba 态 per-layer per-block ≈ **817 KB**（两端都是 bf16，完全相同）。int8 只把 **attention** 减半（1040 vs 2080 B/token/层）：
```
每 token：
  bf16  = overlay → max(attn 34.0, mamba 25.9) = 34.0 KB
  int8  = additive → attn 17.0 + mamba 25.9      = 42.9 KB   ← 反而更高
```
即便 int8 也能 overlay，也只能降到 `max(17.0, 25.9)=25.9`（被 mamba 主导），**永远不会比 bf16 的 34.0 更低**——除非缩小 mamba 态本身。

---

## 3. block size 是第二个放大器（受控实测，删掉硬编码 512 clamp）

当前源码硬编码 `block_size>512 → 512`，而 512 是**最差档**（mamba 13.5MB/block 摊到最少 token）。遍历 block：

| block | 67584 整除 | blocks/req | 容量(tokens) | 并发 | 每 token |
|---|---|---|---|---|---|
| 512（现状） | ✓ | 132 | 811,008 | 12.00x | 48.06 KB |
| **768** | ✓ | 88 | **964,548** | **14.27x** | **40.41 KB** ← int8 最优 |
| 896 | ✗(384) | 76 | 963,257 | 14.25x | 40.46 KB |
| 1024 | ✓ | 66 | 947,010 | 14.01x | 41.16 KB |
| 1408 | ✓ | 48 | 885,028 | 13.10x | 44.04 KB |
| 2560 | ✗ | 27 | 730,550 | 10.81x | 53.35 KB |
| **bf16@512** | ✓ | 132 | **1,028,931** | **15.22x** | **37.88 KB** |

**结论**：把硬编码 512 换成自适应 block（此模型 768 或 1024），int8 从 12.00x → **14.27x**（+19% 容量、每 token 48→40 KB）。但仍**低于** bf16 15.22x——因为 mamba 全价相加 + 少量 padding（@768 mamba 页约 903KB > raw 817KB）。

---

## 4. 双栈内存方案（非硬编码）

### 方案 A（推荐，纯配置层，零风险）——自适应 block
把 `platform.py` 里硬编码的 `block_size>512→512` 改为**按模型结构计算**：
1. 由 attention spec 算 `attn_token_page`（`2·head_size·kvheads·dtype_size`），由 mamba spec 算 `mamba_raw_page`（state shapes×dtype）。
2. 取 `min_block_cover = ceil(mamba_raw_page / attn_token_page)`（保证 attn page 覆盖 mamba raw，无需 padding）。
3. 在 `[min_block_cover, 1536]` 内取**整除 `max_model_len` 且使每 token 最小**的块（本模型 = 768 或 1024）。
4. 该值随并发无关，只随模型结构变——**不是硬编码**。

效果：int8 容量 12.0x→14.27x、每 token 48→40 KB，稳定、无 OOM 风险。

### 方案 B（要让 int8 真正 < bf16，需改代码，中等风险）——消除 mamba 双重成本
int8 < bf16 的根本障碍是 **mamba（bf16）被全价相加且主导**。二选一：
- **B1 缩 mamba 态**：若精度可接受，`--mamba-ssm-cache-dtype bfloat16` 已是 bf16，无法再小；除非用 fp16/量化 mamba（需模型/算子支持）。
- **B2 让 int8 attention 与 mamba 叠加（消除 additive）**：需要 C8-PTH attention 也走 block-outer tile 布局、与 mamba 共 backing（改 FIA section-major 为可叠加布局）。工程量最大但这是唯一能到 `int8≈bf16`（mamba-bound）的路径；要 `int8<bf16` 还得同时缩 mamba。

**现实结论**：在当前「mamba 态 bf16 + C8-PTH section-major」架构下，**int8 的 KV 容量上限就是 ≈14.3x（768 block），无法超过 bf16 的 15.22x**。若业务强要求「int8 内存 < bf16」，必须走 B2（改 attention 布局）或 B1（量化/缩 mamba 态），二者都超出配置层。

---

## 5. 本轮产出（已实机验证）

- **分析报告**：本文件。
- **补丁**：`vllm_ascend_block_adaptive.patch`（方案 A，替换硬编码 512 为**自适应 block**，见同目录；相对已应用的 `vllm_ascend_1224_2.patch` 基线）。
  - 规则：`chosen = 最大的 128 对齐、整除 max_model_len、且 ≤ mamba-hook 自然块(896) 的值`（本模型 = 768）。**完全由模型几何推导，不含任何硬编码数字，随模型/max_model_len 自适应；与并发无关。**
  - 应用：`cd /vllm-workspace/vllm-ascend && git apply vllm_ascend_block_adaptive.patch`
- **实机验证**（受控启动）：
  - int8：block 512 → **768**，KV 容量 **811,008 → 964,548（12.00x → 14.27x，+18.9%）**，每 token 48.06 → 40.41 KB，启动正常 0 OOM。
  - bf16：**不变**（block 仍 512、1,028,931 / 15.22x）——`is_c8_pth_kv_quant` 守卫确保只改 int8，不误伤 bf16。
- **诚实结论**：方案 A 把 int8 从 12.0x 提到 14.27x，但**仍 < bf16 15.22x**。要让「int8 内存 < bf16」必须走方案 B（改 attention 布局消除 additive 计费，或量化/缩 mamba 态），二者非配置/单文件补丁可完成，需评估。

> 备注：本文所有 num_blocks/容量均为本轮实机启动实测（非估算）。每 token 计算口径 = 37.17 GiB / KV 容量 tokens。
