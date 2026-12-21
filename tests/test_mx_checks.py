# SPDX-License-Identifier: BSD-3-Clause
"""Protect the independent CPU dequantization and transform checks."""

from pathlib import Path

import pytest
import torch

from attn_gym_ascend.ops.mxfp8 import rotate


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import check_mx

    return check_mx


def test_fp4_low_nibble_first_and_per_block_scale(checks):
    codes = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8
    ).repeat(1, 4)
    scales = torch.tensor([[[126, 128]]], dtype=torch.uint8)
    expected = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    block = torch.cat([expected, -expected]).repeat(2)
    actual = checks.unpack((codes, scales), 4)
    torch.testing.assert_close(actual, torch.cat([block / 2, block * 2])[None], rtol=0, atol=0)


def test_fp8_ignores_extra_scale_lane(checks):
    codes = torch.ones(1, 2, 96).to(torch.float8_e4m3fn)
    scales = torch.tensor(
        [[[[125, 127], [129, 255]], [[125, 127], [129, 255]]]], dtype=torch.uint8
    )
    actual = checks.unpack((codes, scales), 8)
    expected = (
        torch.tensor([0.25, 1, 4], dtype=torch.float64).repeat_interleave(32).expand_as(actual)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hadamard_reference(checks):
    x = torch.randn(2, 8, 96).bfloat16()
    torch.testing.assert_close(rotate(x), checks.rotate_reference(x), atol=0, rtol=0)


def test_mx_accuracy_gate_is_separate_from_distortion(checks):
    expected = torch.ones(128)
    metrics = checks.compare(expected, expected, expected * 2)
    assert metrics["rel_l2_encoded"] == 0 and metrics["rel_l2_unquantized"] == 0.5
    with pytest.raises(AssertionError, match="encoded operands"):
        checks.compare(expected + 0.02, expected, expected + 0.02)
