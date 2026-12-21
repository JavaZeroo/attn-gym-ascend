# SPDX-License-Identifier: BSD-3-Clause
"""Scope public registry probes to the installed Attention Gym release."""

import pytest


@pytest.fixture
def route_npu(request):
    from attn_gym import backends

    def register(name, expected):
        handler = backends.get_device_backend(name, "npu")
        supported = getattr(backends, "SUPPORTED_OPS", ("chunk_gdn", "chunk_kda"))
        if name not in supported:
            assert handler is None, f"advertised an unreachable {name} handler"
            pytest.skip(f"installed Attention Gym has no {name} dispatch hook")
        assert handler is expected
        old = backends.get_device_backend(name, "cpu")

        def restore():
            if old is None:
                backends.unregister_device_backend(name, "cpu")
            else:
                backends.register_device_backend(name, "cpu", old)

        backends.register_device_backend(name, "cpu", handler)
        request.addfinalizer(restore)

    return register


@pytest.fixture
def fake_slots(monkeypatch):
    import sys
    from types import SimpleNamespace

    from attn_gym_ascend import decode

    def copy_slots(pool, local, ids, initial=None, *, write=False):
        for row in range(local.shape[0]):
            slot = int(ids[row]) if ids is not None else row
            live = ids is None or 0 < slot < len(pool)
            if write:
                if live:
                    pool[slot].copy_(local[row])
            elif live and (initial is None or initial[row]):
                local[row].copy_(pool[slot])
            else:
                local[row].zero_()

    monkeypatch.setattr(decode, "require_a5", lambda _: None)
    monkeypatch.setitem(
        sys.modules, "attn_gym_ascend.ops._state_slots", SimpleNamespace(copy_slots=copy_slots)
    )
