"""Keep the integration entry points portable and host/device work separate."""
import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
PROBE_BUILDERS = (
    "async_step_cancel", "base_swiglu", "lora_swiglu", "qkv_lora_block",
    "qkv_numeric", "qkv_private_combo", "runtime_factor", "static_lora_block",
    "tokenizer_reuse", "vae_fallback", "vae_norm", "vae_precision",
)


class RuntimeAneIntegrationTests(unittest.TestCase):
    def test_portable_shape_descriptors_do_not_require_ignored_exports(self):
        common = dict(schema_version=1, descriptor_version=1, backend="private_runtime_shape",
                      kind="swiglu", layout="out_in", biases=False, lora_inputs=False,
                      hidden=4096, width=12288, tile_k=4096, tile_n=512)
        for rows in (1024, 1536, 2048):
            path = ROOT / f"examples/coreml/qwen21-runtime-shape-r{rows}.json"
            self.assertEqual(json.loads(path.read_text()), dict(common, rows=rows))

    def test_qkv_coordination_is_in_the_main_build(self):
        sources = [f"native/models/qwen21/runtime_private_qkv{suffix}" for suffix in (".cpp", ".mm")]
        present = [source for source in sources if (ROOT / source).is_file()]
        self.assertEqual(len(present), 1)
        self.assertIn(present[0], (ROOT / "tools/native/build.sh").read_text())

    def test_helpers_do_not_silently_link_retired_experiment_builds(self):
        for name in PROBE_BUILDERS:
            with self.subTest(builder=name):
                source = (ROOT / "tools/native" / f"build_qwen21_{name}_probe.sh").read_text()
                self.assertIn('LIB="${TURBOCIDER_NATIVE_LIBRARY_DIR:-$PWD/build/native}"', source)

    def test_creation_acceleration_button_opens_the_current_model_settings(self):
        app = (ROOT / "apps/macos/App.swift").read_text()
        self.assertRegex(app, r'Button\("高级加速与缓存配置"\)\s*\{ showingModelAcceleration = true \}')
        self.assertRegex(app, r'\.sheet\(isPresented: \$showingModelAcceleration\)\s*\{\s*ModelAccelerationSheet\(')

    def test_image_generation_and_editing_share_one_acceleration_entry(self):
        app = (ROOT / "apps/macos/App.swift").read_text()
        panel = (ROOT / "apps/macos/AccelerationView.swift").read_text()
        draft = (ROOT / "apps/macos/StudioState.swift").read_text()
        self.assertNotIn("Qwen21DiTCacheView(", app)
        self.assertIn("Qwen21DiTCacheView(", panel)
        self.assertRegex(draft, r'var usesImageAccelerationSettings: Bool\s*\{\s*'
                              r'\["image.generate", "image.edit", "image.transform"\]\.contains\(operation\)')
        self.assertRegex(app, r'if studio\.draft\.usesImageAccelerationSettings\s*\{\s*'
                            r'Button\("高级加速与缓存配置"\)')

    def test_image_acceleration_panel_has_specific_text_and_loading_groups(self):
        panel = (ROOT / "apps/macos/AccelerationView.swift").read_text()
        self.assertIn('DisclosureGroup("提示词处理")', panel)
        self.assertIn('DisclosureGroup("模型加载与内存")', panel)
        self.assertIn('accessibilityIdentifier("dynamicTextLength")', panel)

    def test_image_draft_settings_are_editable_with_an_idle_local_api(self):
        panel = (ROOT / "apps/macos/AccelerationView.swift").read_text()
        self.assertRegex(panel, r'var draftControlsLocked: Bool\s*\{\s*'
                                r'store\.busy \|\| submitting \|\| studio\.imageInputsBusy\s*\}')
        self.assertIn("Qwen21DiTCacheView(studio: studio, locked: draftControlsLocked)", panel)
        self.assertIn("ModelLoadingSettings(studio: studio, locked: draftControlsLocked)", panel)

    def test_image_acceleration_offers_an_original_gpu_reset(self):
        panel = (ROOT / "apps/macos/AccelerationView.swift").read_text()
        self.assertRegex(panel, r'Button\("还原所有优化"\)\s*\{\s*'
                                r'studio\.restoreOriginalGPU\(installations: library\.installations\)')

    def test_tiny_vae_controls_are_on_the_creation_inspector(self):
        app = (ROOT / "apps/macos/App.swift").read_text()
        panel = (ROOT / "apps/macos/AccelerationView.swift").read_text()
        self.assertNotIn("TinyVAEControls(", panel)
        self.assertRegex(app, r'TinyVAEControls\(\s*draft: \$studio\.draft,[^)]*\)\s*'
                              r'if studio\.draft\.blocksOrdinaryQwenLoRA')

    def test_tiny_vae_home_explains_incompatible_image_models(self):
        app = (ROOT / "apps/macos/App.swift").read_text()
        tiny_vae = (ROOT / "apps/macos/TinyVAEViews.swift").read_text()
        self.assertIn("showsUnavailable: studio.draft.usesImageAccelerationSettings", app)
        self.assertRegex(tiny_vae, r'else if showsUnavailable\s*\{\s*'
                                  r'LabeledContent\("Tiny VAE 与实时预览", value: "当前模型暂不支持"\)')

    def test_macos_build_includes_the_hardware_scoped_manifest_presets(self):
        self.assertTrue((ROOT / "apps/macos/AccelerationPresets.swift").is_file())
        self.assertIn("apps/macos/AccelerationPresets.swift", (ROOT / "tools/native/build_app.sh").read_text())

    def test_default_host_suite_excludes_live_native_and_checkpoint_tests(self):
        filename = ROOT / "tests/native/runtime_ane_integration_suite.py"
        spec = importlib.util.spec_from_file_location("runtime_ane_host_suite", filename)
        suite = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(suite)
        modules = suite.HOST_MODULES
        self.assertEqual(len(modules), len(set(modules)))
        self.assertGreater(len(modules), 70)
        for name in modules:
            self.assertTrue((ROOT / "tests/native" / (name + ".py")).is_file(), name)
        self.assertFalse(set(modules) & {
            "test_contract", "test_qwen21_lifecycle", "test_qwen21_async_step_pair",
            "test_qwen21_convrot_runtime", "test_qwen21_qkv_prefix_snapshot",
            "test_qwen21_scheduler", "test_qwen21_tokenizer_reuse_session",
            "test_qwen21_vae_norm", "test_ane_runtime",
        })
        makefile = (ROOT / "Makefile").read_text()
        self.assertIn("test-qwen21-runtime-host:", makefile)
        self.assertIn('tests/native/runtime_ane_integration_suite.py', makefile)


if __name__ == "__main__":
    unittest.main()
