#!/usr/bin/env python3
"""Build and exercise Wan block streaming with synthetic safetensors."""

import subprocess
import tempfile
from pathlib import Path

from mlx_fixture_runner import ROOT, _mlx_build_flags


def test_wan_block_streaming():
    compile_flags, link_flags = _mlx_build_flags(None, linked=False)
    sources = (
        "tests/native/wan_streaming_test.cpp",
        "native/platform/apple/wan_checkpoint.mm",
        "native/components/weights/affine.cpp",
        "native/runtime/streaming/source_lease.cpp",
        "native/runtime/streaming/canonical_encoding.cpp",
        "native/runtime/memory_manifest.cpp",
        "native/core/common.cpp",
        "native/core/json_keys.cpp",
    )
    with tempfile.TemporaryDirectory(prefix="tc-wan-streaming-") as temporary:
        root = Path(temporary)
        binary = root / "wan-streaming-test"
        # AffineMatrix::slice belongs to the hybrid path and needs the full
        # backend. Link only the production functions used by this fixture.
        subprocess.run([
            *compile_flags, "-fobjc-arc", *(str(ROOT / source) for source in sources),
            "-Wl,-dead_strip", *link_flags, "-o", str(binary),
        ], cwd=ROOT, check=True)
        subprocess.run([str(binary), str(root / "fixture")], cwd=ROOT, check=True, timeout=120)


if __name__ == "__main__":
    test_wan_block_streaming()
