"""Original-code ConvRot W8A8: independent CPU integer oracle and real GPU dispatch."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform == "darwin", "requires Apple Metal")
class OriginalConvrotW8A8Tests(unittest.TestCase):
    def test_cpu_oracle_precision_and_shared_weights(self):
        native = Path(os.environ.get("TURBOCIDER_TEST_NATIVE_DIR", ROOT / "build/native")).resolve()
        manifest = json.loads((native / "runtime-build/runtime-build-manifest.json").read_text())
        for source in manifest["inputs"]["sources"]:
            self.assertEqual(hashlib.sha256((ROOT / source["path"]).read_bytes()).hexdigest(), source["sha256"],
                             "C++ source/header ABI requires the matching native tree: " + source["path"])
        mlx = Path(os.environ.get("MLX_ROOT", Path(sysconfig.get_paths()["purelib"]) / "mlx"))
        compiler = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
        sdk = os.environ.get("SDKROOT") or subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
        with tempfile.TemporaryDirectory(prefix="tc-original-convrot-w8a8-") as directory:
            binary = Path(directory) / "probe"
            subprocess.run([compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-parameter", "-isysroot", sdk, "-mmacosx-version-min=26.2",
                '-DTC_TEST_BOUND_NATIVE_ID="' + manifest["runtime_build_id"] + '"',
                "-I", str(ROOT / "native/core"), "-I", str(ROOT / "bindings/c/include"), "-isystem", str(mlx / "include"),
                str(ROOT / "tests/native/convrot_w8a8_test.cpp"),
                "-L" + str(native), "-lturbocider", "-L" + str(mlx / "lib"), "-lmlx", "-ljaccl",
                "-framework", "Foundation", "-framework", "Metal",
                "-Wl,-rpath," + str(native), "-Wl,-rpath," + str(mlx / "lib"),
                "-o", str(binary)], cwd=ROOT, check=True)
            env = os.environ.copy()
            fused_b = "TURBOCIDER_QWEN21_CONVROT_LORA_FUSED_B"
            env.pop(fused_b, None)
            route_env = {**env, "MLX_ENABLE_TF32": "1"}
            route_env.pop("MLX_METAL_GPU_ARCH", None)

            def route(environment):
                result = subprocess.check_output(
                    [str(binary), "--check-routing"], cwd=ROOT, text=True,
                    timeout=10, env=environment)
                return tuple(result.split())

            hardware, fused, streamed = route(route_env)
            self.assertNotEqual((fused, streamed), ("1", "1"))
            self.assertEqual(route({**route_env, "MLX_ENABLE_TF32": "0"}), (hardware, "0", "0"))
            self.assertEqual(route({**route_env, fused_b: "0"}), (hardware, "0", "0"))
            for architecture in ("", "applegpu_g16p", "applegpu_g17p", "bogus"):
                with self.subTest(architecture=architecture):
                    self.assertEqual(route({**route_env, "MLX_METAL_GPU_ARCH": architecture}),
                                     (hardware, "0", "0") if architecture else (hardware, fused, streamed))

            result = subprocess.run([str(binary), str(Path(directory) / "synthetic-lora.safetensors")],
                                    cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertIn("qwen_convrot_lora=PASS", result.stdout)
            self.assertIn("qwen_convrot_prepared_lora=PASS rank=32 exact_bytes=true", result.stdout)
            if "SKIP M5 TensorOps unavailable" in result.stdout:
                self.skipTest("M5 TensorOps unavailable; raw/packed ConvRot LoRA regression passed")
            self.assertIn("PASS ConvRot original-code W8A8", result.stdout)
            self.assertIn("shared_weights=PASS", result.stdout)
            self.assertIn("shared_a8_cases=", result.stdout)
            if streamed == "1" and env.get("MLX_ENABLE_TF32", "1") == "1" and not env.get("MLX_METAL_GPU_ARCH"):
                self.assertIn("qwen_streamed_lora_a=PASS cases=6 exact_bytes=true", result.stdout)
            self.assertRegex(result.stdout, r"qwen_convrot_fused_b=(PASS cases=13 exact_bytes=true|SKIP unqualified MLX route)")
            env[fused_b] = "0"
            disabled = subprocess.run([str(binary)], cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(disabled.returncode, 0, disabled.stderr + disabled.stdout)
            self.assertIn("qwen_convrot_fused_b=SKIP explicitly disabled", disabled.stdout)
            print(result.stdout.strip())


if __name__ == "__main__":
    unittest.main()
