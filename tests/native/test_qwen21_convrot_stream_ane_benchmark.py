"""The ANE timing harness must reject toggles, fallback and incomplete execution."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/benchmarks"))
from qwen21_convrot_stream_ane_benchmark import edit_specs, validate_route


def completed_route():
    return {"hybrid": {"runtime_failed": False, "runtime_calls_session_total": 224, "runtime_weight": {
        "executor_backend": "private_ane", "data_path": "w8a8_convrot", "io_path": "gpu_iosurface",
        "partition_axis": "intermediate_channels", "ane_channels": 4096, "gpu_channels": 8192,
        "fp32_channel_join_enabled": True, "fixed_program_enabled": True, "program_disabled": False,
        "program_instances_session_total": 1, "fallback_blocks_session_total": 0,
        "prefetch_submissions_session_total": 0, "channel_blocks_session_total": 224,
        "untimed_hybrid_blocks_session_total": 224, "convrot_stage_submissions_session_total": 224,
        "device_io_calls_session_total": 224, "capability_calls_session_total": 3,
        "estimated_bytes": 500 << 20, "source_recipe": "original-i8+fp32-partial-join-v1",
    }}, "qwen_ffn_phases": {"prefill": {"steps_this_request": 1},
        "decode": {"steps_this_request": 7, "actual_rows": 1024}}}


class StreamAneEvidenceTests(unittest.TestCase):
    def test_edit_pairs_preserve_desktop_geometry_and_isolate_output(self):
        gpu = dict(model="qwen-image-2.1", model_variant="qwen-image-2.1-turbo", steps=8,
                   operation="image.edit", width=1024, height=1024, execution="gpu", residency="streamed",
                   qwen21_reference_pixel_budget=512**2, allow_approximation=True, seed=114,
                   inputs=[dict(path="sample.webp")], prompt="Red jacket", tiny_vae=dict(decoder="tiny"),
                   output="existing.png", dump_tensors="existing")
        specs = edit_specs(gpu, Path("measure"), 2)
        self.assertEqual([row["case"] for row in specs], ["warmup", "edit", "edit"])
        self.assertEqual(len({row["request"]["output"] for row in specs}), 3)
        for row in specs:
            self.assertNotIn("dump_tensors", row["request"])
            self.assertNotEqual(row["request"]["output"], gpu["output"])
            self.assertEqual(row["request"]["inputs"], gpu["inputs"])
            self.assertEqual(row["request"]["seed"], gpu["seed"])
        for bad in (dict(steps=6), dict(inputs=gpu["inputs"] * 2), dict(width=512), dict(execution="gpu_ane")):
            with self.assertRaises(ValueError):
                edit_specs(dict(gpu, **bad), Path("measure"), 1)

    def test_1024px_edit_requires_four_real_tiles_per_block(self):
        record = completed_route()
        hybrid = record["hybrid"]
        runtime = hybrid["runtime_weight"]
        record["qwen_ffn_phases"]["prefill"].update(runtime_calls_this_request=0, completed_channel_blocks_this_request=0)
        decode = record["qwen_ffn_phases"]["decode"]
        decode.update(actual_rows=4096, completed_channel_blocks_this_request=224, runtime_calls_this_request=224)
        runtime["ane_rows_session_total"] = 224 * 4096
        runtime["row_alignment"] = 1024
        with self.assertRaises(ValueError):
            validate_route(record, True, decode_rows=4096)
        hybrid["runtime_calls_session_total"] = runtime["device_io_calls_session_total"] = 224 * 4
        decode["runtime_calls_this_request"] = 224 * 4
        validate_route(record, True, decode_rows=4096)
        with self.assertRaises(ValueError):
            validate_route(record, True, decode_rows=4096, tile_rows=4096)
        for tile in (2048, 4096):
            runtime["row_alignment"] = tile
            hybrid["runtime_calls_session_total"] = runtime["device_io_calls_session_total"] = 224 * 4096 // tile
            decode["runtime_calls_this_request"] = hybrid["runtime_calls_session_total"]
            validate_route(record, True, decode_rows=4096, tile_rows=tile)
        runtime["ane_rows_session_total"] -= 1024
        with self.assertRaises(ValueError):
            validate_route(record, True, decode_rows=4096, tile_rows=4096)

    def test_complete_original_int8_split_is_accepted(self):
        validate_route(completed_route(), True)
        validate_route({"hybrid": None}, False)

    def test_toggle_intent_and_gpu_fallback_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_route({"execution": "gpu_ane", "hybrid": {}}, True)
        for key, value in (("fallback_blocks_session_total", 1), ("data_path", "fp16"),
                           ("channel_blocks_session_total", 223), ("convrot_stage_submissions_session_total", 223),
                           ("program_disabled", True), ("device_io_calls_session_total", 0),
                           ("capability_calls_session_total", 0), ("ane_channels", 6144)):
            with self.subTest(key=key):
                record = completed_route()
                record["hybrid"]["runtime_weight"][key] = value
                with self.assertRaises(ValueError):
                    validate_route(record, True)

    def test_control_cannot_hide_private_work_and_decode_must_complete(self):
        with self.assertRaises(ValueError):
            validate_route(completed_route(), False)
        record = copy.deepcopy(completed_route())
        record["qwen_ffn_phases"]["decode"]["steps_this_request"] = 6
        with self.assertRaises(ValueError):
            validate_route(record, True)


if __name__ == "__main__":
    unittest.main()
