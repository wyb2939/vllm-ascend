#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Triton kernels for the per-token-per-head C8 (``C8_PER_TOKEN_HEAD``) KV cache.

Two operator families live here, both driven by the FIA antiquant-mode-5
attention backend (``AscendC8PerTokenHeadAttentionBackendImpl``):

* :func:`dequant_paged_kv_to_dense` -- gather a paged INT8 KV cache and
  dequantize it into a dense BF16 buffer. Replaces the chain of
  gather -> scale gather -> dequantize that feeds
  ``npu_fused_infer_attention_score`` with ``block_table=None``. For every
  output row ``t`` in ``[0, total)``::

      seq  = the request that owns t, i.e. cu_seq_lens[seq] <= t < cu_seq_lens[seq + 1]
      pos  = t - cu_seq_lens[seq]
      slot = block_table[seq, pos // page_size] * page_size + pos % page_size
      out_key[t, h, :] = bf16(fp32(key_cache_flat[slot, h, :]) * k_scale_cache_flat[slot, h])

  with the same for value. Rows at or past ``total`` are left exactly as they
  were found.

* :func:`scatter_scale` / :func:`scatter_kv_scale` -- scatter per-(token,
  head) fp32 scales into the scale cache by slot, in place. They replace
  ``npu_scatter_nd_update_(dst, slots.view(-1, 1), update)`` and coalesce when
  ``slot_mapping`` is ascending (prefill).

Three properties of the dequant kernel matter more than raw throughput:

* The launch grid depends only on the *capacity* of the output buffer, never on
  ``total``. ``total`` changes every decode step, so a grid derived from it
  could not be captured into an ACL graph; a grid derived from the buffer can,
  as an ordinary graph node with no task group and no argument rebinding.
* Nothing is read back to the host. ``total`` arrives as a device tensor and is
  loaded inside the kernel, so there is no ``.item()`` and no host-to-device
  copy to trip up graph capture.
* The multiply happens in fp32. Rounding the scale to bf16 first would add
  roughly 0.4% error, which is the same order as the INT8 quantization itself.

Parallel structure: one program per (request, page)
---------------------------------------------------
The first version of this kernel parallelized over token tiles and resolved each
token's slot inside the kernel, which meant every access was addressed by a full
3-D index tensor built from a *loaded* ``slot``::

    src = slot[:, None, None] * (H * D) + head[None, :, None] * D + dim[None, None, :]

Nothing in that expression lets the compiler prove the tile is contiguous, so it
lowers to an element-by-element gather. Measured result: 97 GB/s against a
~3200 GB/s contiguous copy, and doubling the tile size changed the time by 0.5%,
which is the signature of a per-element cost rather than a starved pipeline.

This version splits the work by (request, page) instead. One page of one request
is, in all four tensors at once, a single contiguous run:

* ``key_cache``  -- ``page_len * H`` rows of ``D`` int8, from ``block * page_size * H * D``
* ``k_scale_cache`` -- ``page_len * H`` fp32, from ``block * page_size * H``
* ``out_key``    -- ``page_len * H`` rows of ``D`` bf16, from ``(cu[seq] + p * page_size) * H * D``

and, crucially, *the same row index addresses all three*. Writing ``row`` for
``token_in_page * H + head``, the element at ``(row, d)`` sits at
``base + row * D + d`` in the cache and at ``base' + row * D + d`` in the output,
while its scale sits at ``scale_base + row``. So every access in the inner loop
is a scalar base plus a pure ``tl.arange`` offset, which is the form the compiler
can vectorize -- and it needs no divisibility between ``page_size``, the tile
size and the head count, because splitting a token across two tiles is harmless
when the unit of work is a row rather than a token.

The page loop keeps the fixed grid: ``program_id(1)`` is the request, so it is a
genuine scalar (a value derived by reduction would not be), and
``program_id(0)`` strides over that request's pages. How many pages exist is
read from ``cu_seq_lens`` on the device, so the launch configuration still
mentions only the buffer capacity, the page size and the batch.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit(do_not_specialize=["num_seqs", "block_table_stride"])
def _dequant_paged_kv_kernel(
    key_cache_ptr,  # int8, flattened to (num_slots, NUM_KV_HEADS, HEAD_SIZE)
    value_cache_ptr,  # int8, same shape
    k_scale_cache_ptr,  # fp32, flattened to (num_slots, NUM_KV_HEADS)
    v_scale_cache_ptr,  # fp32, same shape
    block_table_ptr,  # int32, (num_seqs, max_pages_per_seq)
    cu_seq_lens_ptr,  # int32, (num_seqs + 1,), device-resident
    out_key_ptr,  # bf16, (max_tokens, NUM_KV_HEADS, HEAD_SIZE)
    out_value_ptr,  # bf16, same shape
    num_seqs,
    block_table_stride,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DIM_EXACT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    HEAD_MAJOR_SCALE: tl.constexpr,
):
    seq = tl.program_id(1)
    # The host sizes the grid's request axis from the batch, which is frozen at
    # graph capture; this guard only matters if a caller ever launches a wider
    # grid than the lengths buffer describes.
    if seq < num_seqs:
        # The host fixed the grid from the buffer capacity; how much of that grid
        # does any work is decided here, from device-resident values.  Clamping
        # each request's window to `total` guarantees that no program can write
        # past the valid region even if cu_seq_lens carries stale entries beyond
        # `num_seqs` from an earlier, larger step.
        total = tl.load(cu_seq_lens_ptr + num_seqs).to(tl.int32)
        seq_beg = tl.minimum(tl.load(cu_seq_lens_ptr + seq).to(tl.int32), total)
        seq_end = tl.minimum(tl.load(cu_seq_lens_ptr + seq + 1).to(tl.int32), total)
        seq_len = seq_end - seq_beg

        # A "row" is one (token, head) pair: HEAD_SIZE contiguous elements in
        # both the cache and the output, plus exactly one scale.  Rows rather
        # than tokens, so that neither NUM_KV_HEADS nor PAGE_SIZE has to divide
        # the tile -- a tile ending halfway through a token is still one run.
        row = tl.arange(0, BLOCK_R)
        dim = tl.arange(0, BLOCK_D)
        # (BLOCK_R, BLOCK_D), row-major and gap-free when BLOCK_D == HEAD_SIZE:
        # the tile is then literally elements [0, BLOCK_R * HEAD_SIZE) of one
        # contiguous region.  Loop-invariant on purpose -- everything that moves
        # per iteration below is a scalar, which is what leaves the compiler a
        # provably contiguous access instead of an index tensor to gather from.
        off = row[:, None] * HEAD_SIZE + dim[None, :]

        # Requests whose share of the pages is empty fall straight through, as do
        # all programs on a step where `total` is 0.
        for page in tl.range(tl.program_id(0), tl.cdiv(seq_len, PAGE_SIZE), tl.num_programs(0)):
            first_token = page * PAGE_SIZE
            page_rows = tl.minimum(PAGE_SIZE, seq_len - first_token) * NUM_KV_HEADS
            block = tl.load(block_table_ptr + seq * block_table_stride + page)
            if WIDE_INDEX:
                # A large cache overflows int32 once a page is scaled to an
                # element offset, so widen ahead of the multiply, not after it.
                slot = block.to(tl.int64) * PAGE_SIZE
                dst_token = (seq_beg + first_token).to(tl.int64)
            else:
                slot = block * PAGE_SIZE
                dst_token = seq_beg + first_token
            src_base = slot * (NUM_KV_HEADS * HEAD_SIZE)
            scale_base = slot * NUM_KV_HEADS
            dst_base = dst_token * (NUM_KV_HEADS * HEAD_SIZE)

            # K and V in turn rather than together: the tiles then never share
            # the UB budget, which is what lets BLOCK_R be large enough for the
            # contiguous runs to be worth issuing.  Spelled out twice instead of
            # going through a @triton.jit helper, because a device function
            # taking pointers and constexprs is one more thing that would have to
            # be proven to compile on Triton-Ascend.
            for r0 in tl.range(0, page_rows, BLOCK_R):
                live = row < page_rows - r0
                if DIM_EXACT:
                    tile_live = live[:, None]
                else:
                    # Only reachable for a head size that is not a power of two,
                    # where the tile is padded out to BLOCK_D and masked; the
                    # region is then no longer a single run, and this path trades
                    # speed for generality.
                    tile_live = live[:, None] & (dim < HEAD_SIZE)[None, :]

                k_q = tl.load(key_cache_ptr + (src_base + r0 * HEAD_SIZE) + off, mask=tile_live, other=0)
                row_in_page = r0 + row
                if HEAD_MAJOR_SCALE:
                    scale_offset = (
                        scale_base + (row_in_page % NUM_KV_HEADS) * PAGE_SIZE + row_in_page // NUM_KV_HEADS
                    )
                else:
                    scale_offset = scale_base + row_in_page
                k_s = tl.load(k_scale_cache_ptr + scale_offset, mask=live, other=0.0)
                # fp32 throughout: bf16 keeps 8 mantissa bits, so rounding the
                # scale first would cost about as much accuracy as INT8 storage
                # already does.
                k_out = k_q.to(tl.float32) * k_s[:, None]
                # Round-to-nearest-even matches what torch's .to(bfloat16) does,
                # so the kernel and a torch reference can agree bit for bit.
                tl.store(
                    out_key_ptr + (dst_base + r0 * HEAD_SIZE) + off,
                    k_out.to(out_key_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
                    mask=tile_live,
                )

            for r0 in tl.range(0, page_rows, BLOCK_R):
                live = row < page_rows - r0
                if DIM_EXACT:
                    tile_live = live[:, None]
                else:
                    tile_live = live[:, None] & (dim < HEAD_SIZE)[None, :]

                v_q = tl.load(value_cache_ptr + (src_base + r0 * HEAD_SIZE) + off, mask=tile_live, other=0)
                # Recompute the scale offset here: the K loop's `scale_offset` is
                # a different Triton scope and is not visible in this loop.
                v_row_in_page = r0 + row
                if HEAD_MAJOR_SCALE:
                    v_scale_offset = (
                        scale_base + (v_row_in_page % NUM_KV_HEADS) * PAGE_SIZE + v_row_in_page // NUM_KV_HEADS
                    )
                else:
                    v_scale_offset = scale_base + v_row_in_page
                v_s = tl.load(v_scale_cache_ptr + v_scale_offset, mask=live, other=0.0)
                v_out = v_q.to(tl.float32) * v_s[:, None]
                tl.store(
                    out_value_ptr + (dst_base + r0 * HEAD_SIZE) + off,
                    v_out.to(out_value_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
                    mask=tile_live,
                )


# Upper bound on the elements in one tile.  K and V are processed one after the
# other, so a program holds only one tile's int8 source (1 B/elem), its fp32
# expansion (4 B) and the bf16 result (2 B): about 7 B per tile element, so 8192
# elements sit near 56 KiB and leave plenty of a 192 KiB UB for the compiler's
# own temporaries.  Deliberately conservative -- ``--bench`` sweeps upwards from
# here, and a default that fails to compile is worse than one that is slow.
_MAX_TILE_ELEMS = 8192

# Triton-Ascend rejects a grid larger than this.
_MAX_GRID = 65535


def _floor_power_of_2(value: int) -> int:
    return 1 << (value.bit_length() - 1) if value >= 1 else 1


def _choose_block_t(num_kv_heads: int, head_size: int) -> int:
    """Tokens per tile, in the same units the v1 kernel used.

    Kept in tokens rather than rows so that a ``--bench`` sweep is directly
    comparable against the v1 numbers recorded in the spec.
    """
    elems_per_token = num_kv_heads * triton.next_power_of_2(head_size)
    return max(1, min(128, _floor_power_of_2(_MAX_TILE_ELEMS // max(1, elems_per_token))))


def launch_grid(max_tokens: int, page_size: int, batch: int) -> tuple[int, int]:
    """The launch grid: ``(programs over pages, requests)``.

    Depends only on the output buffer's capacity, the cache's page size, the
    device and the batch -- never on this step's ``total``.  That is what lets the
    call be captured as a plain ACL graph node.

    ``batch`` enters the grid, which is fine because ACL graph capture buckets by
    ``num_tokens`` and decode holds the batch constant inside one graph; the v1
    kernel already relied on the same property by baking ``num_seqs`` into the
    launch.

    The page axis is sized at the vector core count rather than at
    ``batch``-relative share, so that a batch dominated by one long request still
    spreads that request's pages across every core.  The cost is oversubscription
    when every request is long, i.e. ``page_size``-sized blocks queued behind one
    another on a core, which is cheap next to the 64 KiB a page moves.  This is
    the first knob to try if the measured bandwidth is short of the ceiling.
    """
    pages_capacity = max(1, -(-max_tokens // page_size))
    page_progs = min(pages_capacity, get_vectorcore_num(), max(1, _MAX_GRID // max(1, batch)))
    return (max(1, page_progs), batch)


def dequant_paged_kv_to_dense(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    out_key: torch.Tensor,
    out_value: torch.Tensor,
    batch: int,
    block_t: int | None = None,
    multibuffer: bool = False,
    *,
    head_major_scale: bool = False,
) -> None:
    """Dequantize ``cu_seq_lens[batch]`` paged INT8 KV rows into dense BF16.

    Args:
        key_cache: ``(num_blocks, page_size, num_kv_heads, head_size)`` int8.
        value_cache: same shape and dtype as ``key_cache``.
        k_scale_cache: ``(num_blocks, page_size, num_kv_heads)`` float32, sharing
            the slot space of ``key_cache``.
        v_scale_cache: same shape and dtype as ``k_scale_cache``.
        block_table: ``(>= batch, max_pages_per_seq)`` int32, in units of pages.
        cu_seq_lens: ``(>= batch + 1,)`` int32 **on device**.  ``cu_seq_lens[0]``
            must be 0 and ``cu_seq_lens[batch]`` is the number of rows to write.
            Never read on the host.
        out_key: ``(max_tokens, num_kv_heads, head_size)`` bfloat16, preallocated
            and reused across steps.  Rows from ``cu_seq_lens[batch]`` on are not
            touched.
        out_value: same shape and dtype as ``out_key``.
        batch: number of requests.  Frozen into the launch, which is what ACL
            graph capture needs; decode replays a graph at a fixed batch.
        block_t: tokens per tile, for benchmarking.  Must be a power of two.
        multibuffer: hand Triton-Ascend the inner loop to double-buffer.  Off by
            default: it roughly doubles the UB footprint the tile size was chosen
            against, and it is only worth turning on once a real device says the
            headroom is there.

    Returns:
        None; results land in ``out_key`` and ``out_value``.
    """
    if batch <= 0:
        return

    num_blocks, page_size, num_kv_heads, head_size = key_cache.shape
    max_tokens = out_key.shape[0]

    assert key_cache.dtype == torch.int8 and value_cache.dtype == torch.int8, (
        f"expected an int8 KV cache, got {key_cache.dtype}/{value_cache.dtype}"
    )
    assert value_cache.shape == key_cache.shape
    assert k_scale_cache.dtype == torch.float32 and v_scale_cache.dtype == torch.float32, (
        f"expected fp32 scale caches, got {k_scale_cache.dtype}/{v_scale_cache.dtype}"
    )
    scale_shape = (num_blocks, num_kv_heads, page_size) if head_major_scale else (num_blocks, page_size, num_kv_heads)
    assert k_scale_cache.shape == scale_shape, (
        f"scale cache {tuple(k_scale_cache.shape)} does not share the slot space of "
        f"the KV cache {tuple(key_cache.shape)}"
    )
    assert v_scale_cache.shape == k_scale_cache.shape
    # The kernel addresses all four caches by a flat slot index, and its whole
    # reason for existing is that one page is then one contiguous run.  Both only
    # hold when the tensors are contiguous.
    assert key_cache.is_contiguous() and value_cache.is_contiguous()
    assert k_scale_cache.is_contiguous() and v_scale_cache.is_contiguous()

    assert block_table.dtype == torch.int32, f"block_table must be int32, got {block_table.dtype}"
    assert block_table.dim() == 2 and block_table.shape[0] >= batch, (
        f"block_table {tuple(block_table.shape)} does not cover {batch} requests"
    )
    assert block_table.stride(1) == 1, "block_table rows must be contiguous"
    assert cu_seq_lens.dtype == torch.int32, f"cu_seq_lens must be int32, got {cu_seq_lens.dtype}"
    assert cu_seq_lens.numel() >= batch + 1, (
        f"cu_seq_lens holds {cu_seq_lens.numel()} entries, need {batch + 1}"
    )
    assert cu_seq_lens.is_contiguous()

    assert out_key.dtype == out_value.dtype and out_key.shape == out_value.shape
    # The store asks for an explicit round-to-nearest-even downcast, which only
    # means anything when the destination is narrower than the fp32 product.
    assert out_key.dtype in (torch.bfloat16, torch.float16), (
        f"output must be bfloat16 or float16, got {out_key.dtype}"
    )
    assert out_key.shape[1:] == (num_kv_heads, head_size), (
        f"output {tuple(out_key.shape)} does not match the cache layout "
        f"({num_kv_heads}, {head_size})"
    )
    assert out_key.is_contiguous() and out_value.is_contiguous()

    if block_t is None:
        block_t = _choose_block_t(num_kv_heads, head_size)
    assert block_t >= 1 and (block_t & (block_t - 1)) == 0, f"block_t must be a power of two, got {block_t}"

    _dequant_paged_kv_kernel[launch_grid(max_tokens, page_size, batch)](
        key_cache,
        value_cache,
        k_scale_cache,
        v_scale_cache,
        block_table,
        cu_seq_lens,
        out_key,
        out_value,
        batch,
        block_table.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        HEAD_SIZE=head_size,
        PAGE_SIZE=page_size,
        # A tile is BLOCK_R rows of one head each.  Rows rather than tokens, so
        # that neither the head count nor the page size has to divide the tile:
        # a tile that ends halfway through a token is still one contiguous run.
        BLOCK_R=triton.next_power_of_2(block_t * num_kv_heads),
        BLOCK_D=triton.next_power_of_2(head_size),
        # When the head size is a power of two the last axis needs no mask, and
        # the tile is exactly one run of BLOCK_R * HEAD_SIZE elements.
        DIM_EXACT=head_size == triton.next_power_of_2(head_size),
        WIDE_INDEX=max(key_cache.numel(), out_key.numel()) > 0x7FFFFFFF,
        HEAD_MAJOR_SCALE=head_major_scale,
        multibuffer=multibuffer,
    )


@triton.jit
def _scatter_scale_kernel(
    dst_ptr,        # *T, (num_slots, num_kv_heads)  -- scale cache, flat view
    slot_ptr,       # *int32/int64, (num_tokens,)    -- slot per token
    update_ptr,     # *T, (num_tokens, num_kv_heads)  -- per-token-per-head scales
    num_tokens,
    num_kv_heads,
    dst_stride0,    # dst row stride (elems), usually == num_kv_heads
    upd_stride0,    # update row stride (elems), usually == num_kv_heads
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """dst[slot[t], h] = update[t, h].

    Equivalent to npu_scatter_nd_update_(dst.view(-1, num_kv_heads),
    slots.view(-1, 1), update). When slot_mapping is ascending (prefill, which is
    the common case for >1 token), the stores are coalesced/streaming
    (bandwidth-bound) instead of the per-token random-store pathology
    npu_scatter_nd_update_ hits on contiguous int32 indices (profiling showed
    ~1.4ms vs ~0.2ms here for 8k tokens / 1 kv head).
    """
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.arange(0, BLOCK_H)
    mask_t = t < num_tokens
    mask_h = h < num_kv_heads
    mask = mask_t[:, None] & mask_h[None, :]
    slots = tl.load(slot_ptr + t, mask=mask_t, other=0).to(tl.int64)
    u = tl.load(update_ptr + t[:, None] * upd_stride0 + h[None, :], mask=mask, other=0.0)
    tl.store(dst_ptr + slots[:, None] * dst_stride0 + h[None, :], u, mask=mask)


def scatter_scale(
    dst: torch.Tensor,
    slots: torch.Tensor,
    update: torch.Tensor,
) -> None:
    """Scatter per-(token, head) scales into the scale cache by slot, in place.

    ``dst``: (num_slots, num_kv_heads); ``slots``: (num_tokens,) int32/int64;
    ``update``: (num_tokens, num_kv_heads).  Same result as
    ``npu_scatter_nd_update_(dst, slots.view(-1, 1), update)`` but coalesces when
    slots are ascending (prefill).
    """
    num_tokens, num_kv_heads = update.shape
    if num_tokens == 0:
        return
    BLOCK_T = 128
    BLOCK_H = max(1, triton.next_power_of_2(num_kv_heads))
    _scatter_scale_kernel[(triton.cdiv(num_tokens, BLOCK_T),)](
        dst, slots, update,
        num_tokens, num_kv_heads,
        dst.stride(0), update.stride(0),
        BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H,
        num_warps=4,
    )


@triton.jit
def _scatter_kv_scale_kernel(
    k_dst_ptr,      # *T, (num_slots, num_kv_heads) -- k scale cache
    v_dst_ptr,      # *T, (num_slots, num_kv_heads) -- v scale cache
    slot_ptr,       # *int32/int64, (num_tokens,)
    k_upd_ptr,      # *T, (num_tokens, num_kv_heads) -- k scales
    v_upd_ptr,       # *T, (num_tokens, num_kv_heads) -- v scales
    num_tokens,
    num_kv_heads,
    k_dst_stride0, v_dst_stride0, k_upd_stride0, v_upd_stride0,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
):
    """k_dst[slot[t], h] = k_upd[t, h] AND v_dst[slot[t], h] = v_upd[t, h].

    K and V share the same slot_mapping, so the slot load is done once for both.
    One launch + one slot-read pass instead of two scatter_scale calls.
    """
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.arange(0, BLOCK_H)
    mask_t = t < num_tokens
    mask_h = h < num_kv_heads
    mask = mask_t[:, None] & mask_h[None, :]
    slots = tl.load(slot_ptr + t, mask=mask_t, other=0).to(tl.int64)
    if PAGE_SIZE:
        mask = mask & ((slots >= 0) & (slots < NUM_SLOTS))[:, None]
        offset = (
            (slots[:, None] // PAGE_SIZE) * num_kv_heads * PAGE_SIZE
            + h[None, :] * PAGE_SIZE
            + slots[:, None] % PAGE_SIZE
        )
        k_offset = offset
        v_offset = offset
    else:
        k_offset = slots[:, None] * k_dst_stride0 + h[None, :]
        v_offset = slots[:, None] * v_dst_stride0 + h[None, :]
    k_u = tl.load(k_upd_ptr + t[:, None] * k_upd_stride0 + h[None, :], mask=mask, other=0.0)
    v_u = tl.load(v_upd_ptr + t[:, None] * v_upd_stride0 + h[None, :], mask=mask, other=0.0)
    tl.store(k_dst_ptr + k_offset, k_u, mask=mask)
    tl.store(v_dst_ptr + v_offset, v_u, mask=mask)


def scatter_kv_scale(
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    slots: torch.Tensor,
    k_update: torch.Tensor,
    v_update: torch.Tensor,
    *,
    head_major_scale: bool = False,
) -> None:
    """Scatter K and V scales into their caches by slot in one kernel.

    ``k_dst``/``v_dst``: (num_slots, num_kv_heads); ``slots``: (num_tokens,);
    ``k_update``/``v_update``: (num_tokens, num_kv_heads).  Same result as two
    ``scatter_scale`` calls but one launch + one shared slot load.
    """
    num_tokens, num_kv_heads = k_update.shape
    if num_tokens == 0:
        return
    page_size = 0
    num_slots = 0
    if head_major_scale:
        blocks, heads, page_size = k_dst.shape
        assert heads == num_kv_heads and v_dst.shape == k_dst.shape
        assert k_dst.is_contiguous() and v_dst.is_contiguous()
        num_slots = blocks * page_size
    BLOCK_T = 128
    BLOCK_H = max(1, triton.next_power_of_2(num_kv_heads))
    _scatter_kv_scale_kernel[(triton.cdiv(num_tokens, BLOCK_T),)](
        k_dst, v_dst, slots, k_update, v_update,
        num_tokens, num_kv_heads,
        k_dst.stride(0), v_dst.stride(0), k_update.stride(0), v_update.stride(0),
        BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H,
        PAGE_SIZE=page_size, NUM_SLOTS=num_slots,
        num_warps=4,
    )
