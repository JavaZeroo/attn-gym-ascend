"""Packed metadata must never leak between different documents or batches."""

import weakref
from unittest.mock import patch

import pytest
import torch

from attn_gym_ascend._common import host_offsets
from attn_gym_ascend._native import _kda_metadata


def test_host_read_reused_until_view_mutation():
    storage = torch.tensor([0, 1, 1, 67], dtype=torch.int32)
    cu = storage.view(-1)
    with patch.object(cu, "cpu", wraps=cu.cpu) as read:
        offsets = host_offsets(cu, 67)
        assert offsets == [0, 1, 67]
        offsets.clear()
        assert host_offsets(cu, 67) == [0, 1, 67]
        assert read.call_count == 1
        storage[1:3] = 2
        assert host_offsets(cu, 67) == [0, 2, 67]
        assert read.call_count == 2
        with pytest.raises(ValueError, match="covering"):
            host_offsets(cu, 66)
        cu[2] = 1
        with pytest.raises(ValueError, match="nondecreasing"):
            host_offsets(cu, 67)


def test_offsets_do_not_hold_the_batch_or_confuse_distinct_views():
    base = torch.tensor([[0, 3, 7], [0, 1, 7]], dtype=torch.int32)
    first, second = base.unbind()
    assert host_offsets(first, 7) == [0, 3, 7]
    assert host_offsets(second, 7) == [0, 1, 7]
    saved = weakref.ref(second)
    del second
    assert saved() is None


def test_inference_metadata_is_reread():
    with torch.inference_mode():
        cu = torch.tensor([0, 1, 7], dtype=torch.int32)
        assert host_offsets(cu, 7) == [0, 1, 7]
        cu[1] = 7
        assert host_offsets(cu, 7) == [0, 7]


def test_inverse_schedule_tracks_offsets_and_chunk_width():
    offsets, schedule = _kda_metadata((0, 1, 66, 130), 64)
    assert offsets.tolist() == [0, 1, 66, 130]
    assert schedule.tolist() == [0, 0, 1, 0, 1, 1, 2, 0]
    assert offsets.dtype == schedule.dtype == torch.int64
    assert offsets.device.type == schedule.device.type == "cpu"
    assert _kda_metadata((0, 1, 66, 130), 64)[1] is schedule
    assert _kda_metadata((0, 65, 66, 130), 64)[1].tolist() == [0, 0, 0, 1, 1, 0, 2, 0]
    assert _kda_metadata((0, 65, 66, 130), 128)[1].tolist() == [0, 0, 1, 0, 2, 0]
