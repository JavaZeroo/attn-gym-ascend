# SPDX-License-Identifier: BSD-3-Clause
"""Copy live paged rows to and from a fixed-size recurrence workspace."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["slots", "pool_stride"])
def _copy(
    Pool,
    Local,
    Ids,
    Initial,
    slots,
    pool_stride,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    BLOCKS: tl.constexpr,
    USE_INITIAL: tl.constexpr,
    IMPLICIT: tl.constexpr,
    WRITE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // BLOCKS
    col = (pid % BLOCKS) * TILE + tl.arange(0, TILE)
    if IMPLICIT:
        slot = row
        live = slot < slots
    else:
        slot = tl.load(Ids + row).to(tl.int64)
        live = (slot > 0) & (slot < slots)
    if USE_INITIAL:
        live = live & (tl.load(Initial + row) != 0)
    # Never form a pointer from a negative or out-of-range slot.
    cache = Pool + tl.where(live, slot, 0) * pool_stride + col
    local = Local + row * WIDTH + col
    if WRITE:
        data = tl.load(local, mask=col < WIDTH, other=0)
        tl.store(cache, data, mask=(col < WIDTH) & live)
    else:
        data = tl.load(cache, mask=(col < WIDTH) & live, other=0)
        tl.store(local, data, mask=col < WIDTH)


def copy_slots(pool, local, ids, initial=None, *, write=False):
    """Address every element in int64. No host counts, nonzero or tuning."""
    width = local[0].numel()
    tile = min(4096, triton.next_power_of_2(width))
    blocks = triton.cdiv(width, tile)
    _copy[(local.shape[0] * blocks,)](
        pool,
        local,
        ids,
        initial,
        pool.size(0),
        pool.stride(0),
        width,
        tile,
        blocks,
        initial is not None,
        ids is None,
        write,
    )
