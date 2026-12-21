# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for native inputs, reference hashes and opt-in packaging."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "native"))
    import build_wheel

    return build_wheel


def test_training_reference_lists_all_kernel_variants(native):
    reference = json.loads((ROOT / "native/reference.json").read_text())
    assert set(reference) == set(native.VENDORS)
    assert len(reference["kda"]) == 24
    assert len(reference["gdn"]) == 25
    assert sum(k.startswith(native.FINALIZE + "/") for k in reference["kda"]) == 6
    for group in reference.values():
        assert all(len(bytes.fromhex(sha)) == 32 for sha in group.values())
    patch = (ROOT / "native/kda.patch").read_text()
    assert native.HEADER.replace("/arch35", "/op_kernel/arch35") in patch
    assert "useGateInKernel" in patch


def test_native_manifest_rejects_missing_stale_or_extra_files(native, tmp_path):
    obj = tmp_path / "kernel.o"
    checksum = hashlib.sha256(b"payload").hexdigest()
    expected = {obj.name: checksum}
    obj.write_bytes(b"payload")
    with pytest.raises(ValueError, match="Mismatched"):
        native.verify_objects(tmp_path, expected, compare=True)
    meta = obj.with_suffix(".json")
    meta.write_text(json.dumps({"binFileName": obj.stem, "sha256": checksum}))
    assert not native.verify_objects(tmp_path, expected, compare=True)
    with pytest.raises(ValueError, match="reference"):
        native.verify_objects(tmp_path, {obj.name: "0" * 64}, compare=True)
    obj.write_bytes(b"different")
    with pytest.raises(ValueError, match="metadata"):
        native.verify_objects(tmp_path, expected, compare=False)
    (tmp_path / "extra.o").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        native.verify_objects(tmp_path, expected, compare=False)


def test_altered_download_is_rejected_without_refetch(native, tmp_path):
    import sources

    cached = tmp_path / "cached"
    cached.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        sources.fetch_file("https://example.invalid", "0" * 64, cached, download=False)


def test_missing_optional_native_package_reports_build_instructions(monkeypatch):
    from attn_gym_ascend import _native

    def missing(package):
        raise ModuleNotFoundError(package)

    monkeypatch.setattr(_native, "files", missing)
    _native._load_library.cache_clear()
    with pytest.raises(RuntimeError, match="attn-gym-ascend-native"):
        _native._load_library()


def _activate(monkeypatch, root, *names):
    from attn_gym_ascend import _native

    monkeypatch.setattr(_native, "files", lambda package: root)
    monkeypatch.setitem(
        sys.modules, "fla_npu", SimpleNamespace(overlay_vendor_names=lambda: list(names))
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    paths = [
        root / "opp/vendors" / name / "op_api/lib/libcust_opapi.so"
        for name in (*names, "fla_npu_transformer")
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setenv("FLA_NPU_OP_API_LIBS", ":".join(map(str, paths)))
    return paths


def test_launcher_requires_an_active_kda_overlay(tmp_path, monkeypatch):
    from attn_gym_ascend import _native

    _native._load_library.cache_clear()
    monkeypatch.delenv("ATTN_GYM_ASCEND_OP_API_LIB", raising=False)
    _activate(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="active overlays"):
        _native._load_library()
    first, last = _activate(monkeypatch, tmp_path, "fla_npu_overlay_attn_gym_kda")
    with pytest.raises(RuntimeError, match="libattn_gym_ascend"):
        _native._load_library()
    captured = []
    (tmp_path / "libattn_gym_ascend.so").touch()
    monkeypatch.setattr(_native.torch.ops, "load_library", captured.append)
    monkeypatch.setenv("ATTN_GYM_ASCEND_OP_API_LIB", str(last))
    with pytest.raises(RuntimeError, match="ATTN_GYM_ASCEND_OP_API_LIB"):
        _native._load_library()
    monkeypatch.delenv("ATTN_GYM_ASCEND_OP_API_LIB")
    for invalid in (f"{last}:{first}", f"/other{first}:{last}", str(first)):
        monkeypatch.setenv("FLA_NPU_OP_API_LIBS", invalid)
        with pytest.raises(RuntimeError, match="active overlays"):
            _native._load_library()
    monkeypatch.setenv("FLA_NPU_OP_API_LIBS", f"{first}:{last}")
    try:
        _native._load_library()
        _native._load_library()
        assert captured == [str(tmp_path / "libattn_gym_ascend.so")]
    finally:
        _native._load_library.cache_clear()


def test_gdn_rejects_the_known_bad_backward_only(tmp_path, monkeypatch):
    from attn_gym_ascend import _native

    _native.check_gdn_backward.cache_clear()
    try:
        monkeypatch.setattr(_native, "version", lambda _: "26.11.0.dev20261207+db3d36b")
        _activate(monkeypatch, tmp_path, "fla_npu_overlay_gdn921_old")
        with pytest.raises(RuntimeError, match="A_log"):
            _native.check_gdn_backward()
        _activate(monkeypatch, tmp_path, "fla_npu_overlay_gdn921")
        _native.check_gdn_backward()
        _native.check_gdn_backward.cache_clear()
        monkeypatch.setattr(_native, "version", lambda _: "99.0")
        _activate(monkeypatch, tmp_path)
        _native.check_gdn_backward()
    finally:
        _native.check_gdn_backward.cache_clear()


def test_launcher_abi_checks_the_compiled_adapter(native, monkeypatch, tmp_path):
    symbol = "aclnnChunkKdaBwdV2"
    source = tmp_path / "csrc/src/adapter"
    patch = (ROOT / "native/launcher.patch").read_text()
    assert '#include "adapter/stable_chunk_kda_bwd.cpp"' in patch
    assert "ATTN_GYM_ASCEND_OP_API_LIB" not in patch
    assert patch.count("m.impl(") == 1

    calls = {}

    def read(directory):
        assert directory == source
        return calls

    checker = {
        "adapter_calls": read,
        "WILDCARD": "?",
        "parse_headers": lambda path, names: {symbol: ["char_ptr"]},
        "compare": lambda expected, actual: [] if actual == expected else ["mismatch"],
    }
    monkeypatch.setattr(native.runpy, "run_path", lambda path: checker)
    with pytest.raises(ValueError, match="symbols"):
        native.check_launcher(tmp_path, tmp_path)
    calls[symbol] = (source, ["?"])
    with pytest.raises(ValueError, match="Unclassified"):
        native.check_launcher(tmp_path, tmp_path)
    calls[symbol] = (source, ["int64"])
    with pytest.raises(ValueError, match="mismatch"):
        native.check_launcher(tmp_path, tmp_path)
    calls[symbol] = (source, ["char_ptr"])
    native.check_launcher(tmp_path, tmp_path)


def test_local_triton_build_rejects_drift(native, tmp_path):
    import build_triton

    src = tmp_path / "wrong.whl"
    src.write_bytes(b"some-other-wheel")
    with pytest.raises(ValueError, match="pinned"):
        build_triton.build(src, tmp_path)
    with pytest.raises(ValueError, match="C..17 flag"):
        build_triton.patch(b"-std=c++17 -std=c++17")
    with pytest.raises(ValueError, match="launcher content"):
        build_triton.patch(b"unrecognized file -std=c++17")
