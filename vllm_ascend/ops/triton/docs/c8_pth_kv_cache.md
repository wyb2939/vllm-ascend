# c8_pth_kv_cache

## Description

- **Location**: `vllm_ascend/ops/triton/c8_pth_kv_cache.py`; Python entry points `dequant_paged_kv_to_dense`, `scatter_scale`, `scatter_kv_scale`, private kernels `_dequant_paged_kv_kernel`, `_scatter_scale_kernel`, `_scatter_kv_scale_kernel`.
- **Function**: Triton-Ascend kernels for the per-token-per-head C8 (`C8_PER_TOKEN_HEAD`, FIA antiquant mode 5) KV cache.
    - `dequant_paged_kv_to_dense` gathers a paged INT8 K/V cache through `block_table` and writes a dense BF16 (or FP16) buffer, multiplying each `(token, head)` row by its fp32 scale. It replaces the `gather -> scale gather -> dequantize` torch chain that feeds `npu_fused_infer_attention_score` with `block_table=None`. Rows at or past `cu_seq_lens[batch]` are left untouched.
    - `scatter_scale` / `scatter_kv_scale` write per-(token, head) fp32 scales into the scale cache by slot, in place. They replace `npu_scatter_nd_update_(dst, slots.view(-1, 1), update)` and coalesce when `slot_mapping` is ascending (prefill).
- **Formula**: For output row `t` in `[0, total)`, with `seq` the request owning `t` and `pos = t - cu_seq_lens[seq]`:

  ```text
  slot = block_table[seq, pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
  out_key[t, h, :]   = cast_rtne( fp32(key_cache[slot, h, :])   * k_scale_cache[slot, h] )
  out_value[t, h, :] = cast_rtne( fp32(value_cache[slot, h, :]) * v_scale_cache[slot, h] )
  ```

  Scale scatter: `dst[slot[t], h] = update[t, h]`, and for the fused variant the same with K and V sharing one slot load.

- **Algorithm flow**:
    1. `dequant_paged_kv_to_dense` validates dtypes, shapes, contiguity and strides, then launches a grid `(programs over pages, requests)` that depends only on the output buffer capacity, page size and batch -- never on this step's `total`.
    2. Each program (`program_id(1)` = request, `program_id(0)` strides over that request's pages) loads `total` and its own `[seq_beg, seq_end)` window from the device-resident `cu_seq_lens`, clamping to `total`.
    3. For each page it reads the block id, computes scalar `src_base` / `scale_base` / `dst_base`, and iterates over rows (one `(token, head)` pair each) in `BLOCK_R` tiles, K then V. Every inner access is a scalar base plus a pure `tl.arange` offset, so the compiler can vectorize it.
    4. The multiply is fp32 and the store uses explicit round-to-nearest-even downcast to the output dtype.
    5. `scatter_scale` / `scatter_kv_scale` launch one program per `BLOCK_T` tokens, load the slot per token once, and store the `(token, head)` scales into the addressed cache rows.
- **Supported modes**: Ascend NPU eager execution and ACL graph capture/replay with Triton-Ascend. Atlas A2, Atlas A3, and 950PR&950DT Products (N/A where hardware validation is not established by this document).

## Parameters

### dequant_paged_kv_to_dense

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `key_cache` | Input | Paged K cache, `(num_blocks, page_size, num_kv_heads, head_size)`, contiguous | int8 | ND |
| `value_cache` | Input | Paged V cache, same shape/dtype as `key_cache` | int8 | ND |
| `k_scale_cache` | Input | Per-(slot, head) K scales, `(num_blocks, page_size, num_kv_heads)`, contiguous | float32 | ND |
| `v_scale_cache` | Input | Per-(slot, head) V scales, same shape/dtype as `k_scale_cache` | float32 | ND |
| `block_table` | Input | Page table, `(>= batch, max_pages_per_seq)`, row-contiguous | int32 | ND |
| `cu_seq_lens` | Input | Device-resident cumulative lengths, `(>= batch + 1,)`, `cu_seq_lens[0] == 0`, `cu_seq_lens[batch] == total`; never read on host | int32 | ND |
| `out_key` | Output | Dense K buffer, `(max_tokens, num_kv_heads, head_size)`, preallocated/reused; rows `>= total` untouched | bfloat16 / float16 | ND |
| `out_value` | Output | Dense V buffer, same shape/dtype as `out_key` | bfloat16 / float16 | ND |
| `batch` | Attribute | Number of requests, frozen into the launch for graph capture | Integer, runtime | Scalar |
| `block_t` | Attribute | Tokens per tile for benchmarking; power of two; default chosen from `_MAX_TILE_ELEMS` | Integer, runtime | Scalar |
| `multibuffer` | Attribute | Enable Triton-Ascend inner-loop double buffering; off by default | bool | Scalar |
| Return value | Output | `None`; results land in `out_key` / `out_value` | `None` | N/A |

### scatter_scale / scatter_kv_scale

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `dst` / `k_dst`, `v_dst` | Input/Output | Scale cache, `(num_slots, num_kv_heads)`, updated in place | float32 | ND |
| `slots` | Input | Slot per token, `(num_tokens,)` | int32 / int64 | 1D |
| `update` / `k_update`, `v_update` | Input | Per-(token, head) scales, `(num_tokens, num_kv_heads)` | float32 | ND |
| Return value | Output | `None`; `dst` modified in place | `None` | N/A |
| `num_tokens`, `num_kv_heads`, strides | Internal attributes | Runtime scalars and element strides from tensor metadata | Integer | Scalars |
| `BLOCK_T`, `BLOCK_H`, `num_warps` | Internal attributes | 128 tokens per program, next-pow2 head count, 4 warps | Integer, compile-time | Scalars |

## Constraints

- All tensors must reside on the same NPU. CPU inference is not supported; CPU unit tests mock the Triton entry point and numerical comparisons run on NPU.
- `dequant_paged_kv_to_dense`: caches and outputs must be contiguous; `block_table` must be int32 with contiguous rows and cover `batch` requests; `cu_seq_lens` must be int32, contiguous, and hold at least `batch + 1` entries; `out_key`/`out_value` must be contiguous bf16 or fp16 with trailing shape `(num_kv_heads, head_size)`.
- The launch grid depends only on buffer capacity, page size and batch, so it is capturable as a plain ACL graph node. `total` is loaded on device; there is no `.item()` or host-to-device copy.
- Real tokens must not target the same destination; padded rows are expected to be clamped by the caller. Deterministic ordering for overlapping writes is N/A.
- `scatter_scale` / `scatter_kv_scale` preserve all unselected cache rows; they do not synchronize competing writes to the same bytes.
- Forward inference only; autograd backward support is N/A.

## Origin and Differences

- **Origin**: Developed from scratch for the per-token-per-head C8 KV cache path. `dequant_paged_kv_to_dense` replaces the torch gather/dequant chain in `AscendC8PerTokenHeadAttentionBackendImpl` (`vllm_ascend/attention/attention_v1.py`); the scatter kernels replace `npu_scatter_nd_update_` scale writes in `vllm_ascend/device/device_op.py`.
- **Differences**:
    - On NPU, the v1 token-tiled kernel lowered to an element-by-element gather (~97 GB/s vs ~3200 GB/s contiguous copy). This version parallelizes by `(request, page)` so each page is one contiguous run in the cache, the scale cache and the output, and the compiler can vectorize.
    - The multiply stays in fp32 (rounding scales to bf16 first would add ~0.4% error, comparable to INT8 quantization itself); the store uses explicit RTNE downcast to match `torch.to(bfloat16)` bit for bit.
    - The scatter kernels coalesce ascending prefill slots instead of the per-token random-store pathology of `npu_scatter_nd_update_` on contiguous int32 indices.

## Test Cases

Single-operator accuracy tests are placed under the nightly single-card Triton operator directory:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_c8_pth_kv_cache.py
```

Numerical comparisons against a CPU reference require `rtol=0, atol=0` for the RTNE-exact dequant and byte-exact scale scatter. CPU dispatch tests live in the unit-test suite with a mocked Triton entry point.

## Example

```python
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.c8_pth_kv_cache import dequant_paged_kv_to_dense

blocks, page_size, heads, dim, batch, max_tokens = 8, 128, 2, 64, 2, 512
key = torch.randint(-128, 127, (blocks, page_size, heads, dim), dtype=torch.int8, device="npu")
value = torch.randint(-128, 127, (blocks, page_size, heads, dim), dtype=torch.int8, device="npu")
k_scale = torch.rand(blocks, page_size, heads, dtype=torch.float32, device="npu")
v_scale = torch.rand(blocks, page_size, heads, dtype=torch.float32, device="npu")
block_table = torch.arange(batch * 2, dtype=torch.int32, device="npu").view(batch, 2)
cu_seq_lens = torch.tensor([0, 100, 200], dtype=torch.int32, device="npu")
out_k = torch.zeros(max_tokens, heads, dim, dtype=torch.bfloat16, device="npu")
out_v = torch.zeros(max_tokens, heads, dim, dtype=torch.bfloat16, device="npu")

dequant_paged_kv_to_dense(key, value, k_scale, v_scale, block_table, cu_seq_lens, out_k, out_v, batch)
torch.npu.synchronize()
```
