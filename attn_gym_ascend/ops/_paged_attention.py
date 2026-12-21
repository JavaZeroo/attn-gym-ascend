# SPDX-License-Identifier: BSD-3-Clause
"""Online attention over logical rows in flat training pools or non-contiguous pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _flat_rows(Select, row, topk, col, left, first, end):
    # Training sparse ids are document-relative and retain multiplicity.
    window = row + 1 - left
    slot = col - window
    sparse = (slot >= 0) & (slot < topk)
    slot = tl.where(sparse, slot, 0)
    idx = tl.load(Select + row * topk + slot, mask=sparse, other=-1).to(tl.int64)
    selected = (idx >= 0) & (idx < end - first)
    inside = col < window
    pos = tl.where(inside, left + col, first + tl.where(selected, idx, 0))
    valid = inside | (sparse & selected)
    return tl.where(valid, pos, 0), valid


@triton.jit(
    do_not_specialize=[
        "pages",
        "capacity",
        "topk",
        "window",
        "scale",
        "ks0",
        "ks1",
        "ks2",
        "vs0",
        "vs1",
        "vs2",
    ]
)
def _attend(
    Query,
    Tail,
    Key,
    Value,
    Table,
    Sequence,
    Visible,
    Select,
    Length,
    Sink,
    Out,
    Lse,
    pages,
    capacity,
    topk,
    window,
    scale,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    MLA: tl.constexpr,
    HAS_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    PAGED: tl.constexpr,
    SHARED: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # Grid partitions are query, KV head, and a tile of sharing query heads.
    TILES: tl.constexpr = (GROUP + M - 1) // M
    KV_HEADS: tl.constexpr = H // GROUP
    # A separate 512-wide V would overflow the A5 local buffer. Each
    # program reads the full Q/K but accumulates only half of the output.
    PARTS: tl.constexpr = 2 if WIDTH == 512 and not SHARED else 1
    VALUE_WIDTH: tl.constexpr = WIDTH // PARTS
    job = tl.program_id(0).to(tl.int64)
    pid = job // PARTS
    row = pid // (TILES * KV_HEADS)
    kv_head = (pid // TILES) % KV_HEADS
    group_row = (pid % TILES) * M + tl.arange(0, M)
    head = kv_head * GROUP + group_row
    live = group_row < GROUP
    dim = tl.arange(0, WIDTH)
    qrow = row * H + head
    query = tl.load(Query + qrow[:, None] * WIDTH + dim[None, :], mask=live[:, None], other=0)
    seq = tl.load(Sequence + row).to(tl.int64)
    end = tl.load(Visible + row).to(tl.int64)
    if MLA:
        rdim = tl.arange(0, 64)
        tail = tl.load(Tail + qrow[:, None] * 64 + rdim[None, :], mask=live[:, None], other=0)
    if not PAGED:
        left = tl.load(Length + row).to(tl.int64)
        steps = topk + row + 1 - left
    elif MLA:
        steps = end
    else:
        # The shared raw-token source owns the incomplete block at the
        # window boundary. Sparse slots before it retain multiplicity.
        start = tl.maximum(end - window, 0) // RATIO * RATIO
        count = topk.to(tl.int64)
        if HAS_LEN:
            count = tl.minimum(count, tl.maximum(tl.load(Length + row).to(tl.int64), 0))
        selected = count * RATIO
        steps = selected + tl.maximum(tl.minimum(end, capacity.to(tl.int64) * PAGE) - start, 0)
    if HAS_SINK:
        old = tl.load(Sink + head, mask=live, other=0).to(tl.float32)
        total = tl.full((M,), 1.0, tl.float32)
    else:
        old = tl.full((M,), -float("inf"), tl.float32)
        total = tl.full((M,), 0.0, tl.float32)
    vdim = (job % PARTS) * VALUE_WIDTH + tl.arange(0, VALUE_WIDTH)
    acc = tl.full((M, VALUE_WIDTH), 0.0, tl.float32)
    for b in range(tl.cdiv(steps, N)):
        col = b.to(tl.int64) * N + tl.arange(0, N)
        if not PAGED:
            logical, valid = _flat_rows(Select, row, topk, col, left, seq, end)
        elif MLA:
            logical = col
            valid = col < steps
        else:
            slot = tl.where(col < selected, col // RATIO, 0)
            block = tl.load(Select + row * topk + slot, mask=col < selected, other=-1).to(tl.int64)
            entry = tl.maximum(block, 0) * RATIO + col % RATIO
            logical = tl.where(col < selected, entry, start + col - selected)
            valid = (col < steps) & tl.where(col < selected, (block >= 0) & (entry < start), True)
        if PAGED:
            valid = valid & (logical // PAGE < capacity)
            safe = tl.where(valid, logical, 0)
            page = tl.load(Table + seq * capacity + safe // PAGE, mask=valid, other=0).to(tl.int64)
            valid = valid & (page >= 0) & (page < pages)
            page = tl.where(valid, page, 0)
            offset = safe % PAGE
        else:
            page = logical
            offset = 0
        k_base = page * ks0 + offset * ks1 + kv_head * ks2
        k = tl.load(Key + k_base[:, None] + dim[None, :], mask=valid[:, None], other=0)
        v_base = page * vs0 + offset * vs1 + kv_head * vs2
        score = tl.dot(query, tl.trans(k))
        if MLA:
            r = tl.load(Value + v_base[:, None] + rdim[None, :], mask=valid[:, None], other=0)
            score = score + tl.dot(tail, tl.trans(r))
        if SHARED:
            v = k
        else:
            v = tl.load(Value + v_base[:, None] + vdim[None, :], mask=valid[:, None], other=0)
        score = tl.where(valid[None, :], score * scale, -float("inf"))
        new = tl.maximum(old, tl.max(score, axis=1))
        shift = tl.where(new == -float("inf"), 0.0, new)
        w = tl.exp(score - shift[:, None])
        alpha = tl.where(old == float("inf"), 1.0, tl.exp(old - shift))
        total = total * alpha + tl.sum(w, axis=1)
        acc = acc * alpha[:, None] + tl.dot(w.to(query.dtype), v)
        old = new
    denom = tl.where(total > 0.0, total, 1.0)
    tl.store(Out + qrow[:, None] * WIDTH + vdim[None, :], acc / denom[:, None], mask=live[:, None])
    tl.store(Lse + qrow, old + tl.log(denom), mask=live & (job % PARTS == 0))


def launch(q, qr, k, v, table, seq, visible, ids, widths, sink, ratio, window, scale):
    n, h, d = q.shape
    group = h // k.size(2)
    # A5 UB fits one 16 x 512 latent tile with rotary scores and FP32 accumulation.
    m = 16
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse = torch.empty((n, h), dtype=torch.float32, device=q.device)
    with torch.npu.device(q.device):
        _attend[(n * k.size(2) * triton.cdiv(group, m),)](
            q.contiguous(),
            None if qr is None else qr.contiguous(),
            k,
            v,
            table.contiguous(),
            seq,
            visible,
            seq if ids is None or not ids.numel() else ids.contiguous(),
            None if widths is None else widths.contiguous(),
            None if sink is None else sink.contiguous(),
            out,
            lse,
            k.size(0),
            table.size(1),
            0 if ids is None else ids.size(1),
            window,
            scale,
            *k.stride()[:3],
            *v.stride()[:3],
            h,
            group,
            d,
            k.size(1),
            ratio,
            qr is not None,
            widths is not None,
            sink is not None,
            True,
            qr is not None,
            m,
            16 if qr is not None else 32,
        )
    return out, lse


@triton.jit(do_not_specialize=["topk", "scale"])
def _gather_backward(
    Q,
    R,
    K,
    V,
    Select,
    First,
    End,
    Left,
    Sink,
    Dy,
    Lse,
    Delta,
    Single,
    Dq,
    Dr,
    Dk,
    Dv,
    Ds,
    topk,
    scale,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    MLA: tl.constexpr,
    SHARED: tl.constexpr,
    HAS_SINK: tl.constexpr,
    GRAD: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    TILES: tl.constexpr = (GROUP + M - 1) // M
    NK: tl.constexpr = H // GROUP
    pid = tl.program_id(0).to(tl.int64)
    row = pid // (TILES * NK)
    kv = (pid // TILES) % NK
    g = (pid % TILES) * M + tl.arange(0, M)
    live = g < GROUP
    h = kv * GROUP + g
    t = row * H + h
    first = tl.load(First + row).to(tl.int64)
    end = tl.load(End + row).to(tl.int64)
    left = tl.load(Left + row).to(tl.int64)
    steps = topk + row + 1 - left
    d = tl.arange(0, WIDTH)
    idx = t[:, None] * WIDTH + d[None, :]
    q = tl.load(Q + idx, mask=live[:, None], other=0)
    dy = tl.load(Dy + idx, mask=live[:, None], other=0)

    lse = tl.load(Lse + t, mask=live, other=0)
    base = tl.where(lse == -float("inf"), 0.0, lse)
    if MLA:
        r = tl.arange(0, 64)
        rid = t[:, None] * 64 + r[None, :]
        qr = tl.load(R + rid, mask=live[:, None], other=0)
    if HAS_SINK:
        sink = tl.load(Sink + h, mask=live, other=0).to(tl.float32)
        p_sink = tl.where(sink == float("inf"), 1.0, tl.exp(sink - base))
    # The first pass computes E[dy.v] in FP32. Using the rounded BF16
    # output for this term produces spurious gradients on one-key rows.
    # The second pass visits the same slots and accumulates all gradients.
    if not GRAD:
        mass = tl.full((M,), 0.0, tl.float32)
        weighted = tl.full((M,), 0.0, tl.float32)
        smallest = end
        largest = -end - 1
        count = 0
    else:
        delta = tl.load(Delta + t, mask=live, other=0)
        single = tl.load(Single + row)
        fixed = live & (single > 0)
        if HAS_SINK:
            fixed = fixed & (sink == -float("inf"))
        dq = tl.full((M, WIDTH), 0.0, tl.float32)
        if MLA:
            dr = tl.full((M, 64), 0.0, tl.float32)
        if HAS_SINK:
            tl.store(Ds + t, -p_sink * delta, mask=live)
    for i in range(tl.cdiv(steps, N)):
        col = i.to(tl.int64) * N + tl.arange(0, N)
        loc, valid = _flat_rows(Select, row, topk, col, left, first, end)
        if not GRAD:
            smallest = tl.minimum(smallest, tl.min(tl.where(valid, loc, end), axis=0))
            largest = tl.maximum(largest, tl.max(tl.where(valid, loc, -1), axis=0))
            count += tl.sum(valid.to(tl.int32), axis=0)
        loc = loc * NK + kv
        key_id = loc[:, None] * WIDTH + d[None, :]
        k = tl.load(K + key_id, mask=valid[:, None], other=0)
        a = tl.sum(q[:, None, :].to(tl.float32) * k[None, :, :].to(tl.float32), axis=2)
        if MLA:
            rotary_id = loc[:, None] * 64 + r[None, :]
            kr = tl.load(V + rotary_id, mask=valid[:, None], other=0)
            a = a + tl.sum(qr[:, None, :].to(tl.float32) * kr[None, :, :].to(tl.float32), axis=2)
        if SHARED:
            v = k
        else:
            v = tl.load(V + key_id, mask=valid[:, None], other=0)
        p = tl.where(valid[None, :] & live[:, None], tl.exp(a * scale - base[:, None]), 0.0)
        dp = tl.sum(dy[:, None, :].to(tl.float32) * v[None, :, :].to(tl.float32), axis=2)
        if not GRAD:
            mass += tl.sum(p, axis=1)
            weighted += tl.sum(tl.where(valid[None, :], p * dp, 0.0), axis=1)
        else:
            # With only one distinct row and no finite sink, the result
            # is exactly its value even if it appears in multiple slots.
            # Avoid an inexact division in dQ/dK and normalize dV exactly.
            p = tl.where(fixed[:, None] & valid[None, :], single, p)
            ds = tl.where(valid[None, :] & ~fixed[:, None], p * (dp - delta[:, None]) * scale, 0.0)
            dq = dq + tl.sum(ds[:, :, None] * k[None, :, :].to(tl.float32), axis=1)
            if MLA:
                dr = dr + tl.sum(ds[:, :, None] * kr[None, :, :].to(tl.float32), axis=1)
            dk = tl.sum(ds[:, :, None] * q[:, None, :].to(tl.float32), axis=0)
            dv = tl.sum(p[:, :, None] * dy[:, None, :].to(tl.float32), axis=0)
            if SHARED:
                dk = dk + dv
            else:
                tl.atomic_add(Dv + key_id, dv, mask=valid[:, None], sem="relaxed")
            tl.atomic_add(Dk + key_id, dk, mask=valid[:, None], sem="relaxed")
            if MLA:
                drk = tl.sum(ds[:, :, None] * qr[:, None, :].to(tl.float32), axis=0)
                tl.atomic_add(Dv + rotary_id, drk, mask=valid[:, None], sem="relaxed")
    if not GRAD:
        if HAS_SINK:
            mass += p_sink
        # KV row selection is shared across all heads of a query.
        weight = tl.where(smallest == largest, 1.0 / tl.maximum(1, count), 0.0)
        tl.store(Single + row, weight, mask=pid % (TILES * NK) == 0)
        tl.store(Delta + t, weighted / tl.where(mass > 0.0, mass, 1.0), mask=live)
    else:
        tl.store(Dq + idx, dq, mask=live[:, None])
        if MLA:
            tl.store(Dr + rid, dr, mask=live[:, None])


def gather_forward(q, qr, k, v, ids, first, end, left, sink, scale):
    t, h, d = q.shape
    g = h // k.size(1)
    m = 16
    n = 16 if d == 512 else 32
    shared = qr is not None or v is None
    parts = 2 if d == 512 and not shared else 1
    grid = (t * k.size(1) * triton.cdiv(g, m) * parts,)
    out = q.new_empty(q.shape)
    lse = q.new_empty(q.shape[:2], dtype=torch.float32)
    vk = v if v is not None else k
    with torch.npu.device(q.device):
        _attend[grid](
            q,
            qr,
            k,
            vk,
            None,
            first,
            end,
            ids if ids.size(1) else first,
            left,
            sink,
            out,
            lse,
            k.size(0),
            1,
            ids.size(1),
            0,
            scale,
            k.stride(0),
            0,
            k.stride(1),
            vk.stride(0),
            0,
            vk.stride(1),
            h,
            g,
            d,
            1,
            1,
            qr is not None,
            True,
            sink is not None,
            False,
            shared,
            m,
            n,
        )
    return out, lse


def _backward_tiles(width, group, shared):
    # Share the K/V loads across query heads. One-column reductions were
    # inaccurate on A5, so cap the head tile before reducing N below two.
    if group < 4:
        return 2, 4
    if width == 512:
        return (4 if group < 8 else 8), 2
    if group >= 12:
        return 16, (2 if width == 256 else 4)
    return (4 if group < 8 else 8), (4 if shared or width == 256 else 8)


def gather_backward(q, qr, k, v, ids, first, end, left, sink, scale, lse, dy):
    t, h, d = q.shape
    g = h // k.size(1)
    shared = qr is not None or v is None
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dr = torch.empty_like(qr) if qr is not None else None
    dv = torch.zeros_like(v, dtype=torch.float32) if v is not None else None
    ds = torch.empty_like(lse) if sink is not None else None
    delta = torch.empty_like(lse)
    single = lse.new_empty((t,))
    m, n = _backward_tiles(d, g, shared)
    grid = (t * k.size(1) * triton.cdiv(g, m),)
    with torch.npu.device(q.device):
        for grad in (False, True):
            _gather_backward[grid](
                q,
                qr,
                k,
                v,
                ids if ids.size(1) else first,
                first,
                end,
                left,
                sink,
                dy,
                lse,
                delta,
                single,
                dq,
                dr,
                dk,
                dv,
                ds,
                ids.size(1),
                scale,
                h,
                g,
                d,
                qr is not None,
                shared,
                sink is not None,
                grad,
                m,
                n,
                multibuffer=False,
            )
    return (
        dq,
        dr,
        dk.to(k.dtype),
        None if dv is None else dv.to(v.dtype),
        None if ds is None else ds.sum(0).to(sink.dtype),
    )
