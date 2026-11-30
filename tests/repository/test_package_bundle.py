"""Package publication and loader compatibility checks."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/native"))
import package_bundle as PACKAGE


class PackageMinimumTests(unittest.TestCase):
    def test_minimum_includes_helpers_and_linked_libraries(self):
        app = Path("TurboCiderNativeApp")
        helper = Path("ltx-video-finalizer")
        library = Path("libmlx.dylib")
        binaries = [app, helper, library]
        fixtures = {
            app: "Load command 1\n cmd LC_BUILD_VERSION\n platform 1\n minos 26.2\n",
            helper: "Load command 1\n cmd LC_BUILD_VERSION\n platform MACOS\n minos 26.4.1\n",
            library: "Load command 1\n cmd LC_VERSION_MIN_MACOSX\n version 15.0\n",
        }

        def read_commands(command, **kwargs):
            self.assertEqual(command[:4], ["otool", "-arch", "arm64", "-l"])
            return fixtures[Path(command[4])]

        with patch.object(PACKAGE.subprocess, "check_output", side_effect=read_commands):
            self.assertEqual(PACKAGE.package_minimum(binaries, ""), "26.4.1")
            self.assertEqual(PACKAGE.package_minimum(binaries, "26.5"), "26.5")
            with self.assertRaisesRegex(ValueError, "26.4.*26.4.1.*ltx-video-finalizer"):
                PACKAGE.package_minimum(binaries, "26.4")

    def test_unexpected_macho_platform_and_invalid_override_fail(self):
        binary = Path("unexpected")
        with patch.object(PACKAGE.subprocess, "check_output",
                          return_value="Load command 1\n cmd LC_BUILD_VERSION\n platform 2\n minos 17.1\n"):
            with self.assertRaisesRegex(ValueError, "no arm64 macOS deployment version"):
                PACKAGE.minimum_macos(binary)
        with patch.object(PACKAGE, "minimum_macos", return_value="26.2"):
            with self.assertRaisesRegex(ValueError, "invalid macOS version"):
                PACKAGE.package_minimum([binary], "26.2 beta")


class PackagePublicationTests(unittest.TestCase):
    items = ("TurboCider.app", "cli", "comfyui")

    def setUp(self):
        fixture = tempfile.TemporaryDirectory(prefix="tc-package-")
        self.addCleanup(fixture.cleanup)
        self.destination = Path(fixture.name) / "output with spaces"
        self.destination.mkdir()
        self.stage = self.destination / ".staged"
        self.stage.mkdir()
        for folder, marker in ((self.destination, "previous"), (self.stage, "candidate")):
            for name in self.items:
                item = folder / name
                item.mkdir()
                (item / marker).write_text(marker)
        (self.destination / "unrelated.zip").write_text("keep")

    def assert_items(self, folder, marker):
        for name in self.items:
            self.assertEqual((folder / name / marker).read_text(), marker)
        self.assertEqual((self.destination / "unrelated.zip").read_text(), "keep")

    def test_busy_package_keeps_entire_previous_generation(self):
        app = self.destination / "TurboCider.app"
        with patch("check_package_in_use.running_processes",
                   return_value=f"  42 {app}/Contents/MacOS/TurboCiderNativeApp"):
            with self.assertRaisesRegex(ValueError, "PID 42"):
                PACKAGE.publish(self.stage, self.destination)
        self.assert_items(self.destination, "previous")
        self.assert_items(self.stage, "candidate")

    def test_publish_rollback_keeps_entire_previous_generation(self):
        original_rename = Path.rename

        def rename(path, target):
            if path == self.stage / "cli":
                raise OSError("fixture publication failed")
            return original_rename(path, target)

        with (patch("check_package_in_use.running_processes", return_value=""),
              patch.object(Path, "rename", rename)):
            with self.assertRaisesRegex(OSError, "fixture publication failed"):
                PACKAGE.publish(self.stage, self.destination)
        self.assert_items(self.destination, "previous")
        self.assert_items(self.stage, "candidate")
        self.assertFalse((self.stage / ".previous").exists())

    def test_marked_release_publishes_verified_zip_with_app_and_cli(self):
        zip_name = "TurboCider-macOS.zip"
        (self.destination / zip_name).write_text("previous zip")
        with patch("check_package_in_use.running_processes", return_value=""):
            with self.assertRaisesRegex(ValueError, "did not create"):
                PACKAGE.publish(self.stage, self.destination, include_zip=True)
            self.assert_items(self.destination, "previous")
            (self.stage / zip_name).write_text("verified zip")
            PACKAGE.publish(self.stage, self.destination, include_zip=True)
        self.assert_items(self.destination, "candidate")
        self.assert_items(self.stage / ".previous", "previous")
        self.assertEqual((self.destination / zip_name).read_text(), "verified zip")

    def test_rollback_attempts_other_items_after_a_restore_fails(self):
        original_rename = Path.rename

        def rename(path, target):
            if path == self.stage / "comfyui":
                raise OSError("fixture publish failure")
            if path == self.destination / "cli" and target == self.stage / "cli":
                raise OSError("fixture cli restore failure")
            return original_rename(path, target)

        with (patch("check_package_in_use.running_processes", return_value=""),
              patch.object(Path, "rename", rename)):
            with self.assertRaisesRegex(OSError, "fixture publish failure.*fixture cli restore failure"):
                PACKAGE.publish(self.stage, self.destination)
        for name in ("TurboCider.app", "comfyui"):
            self.assertEqual((self.destination / name / "previous").read_text(), "previous")
        self.assertEqual((self.stage / ".previous/cli/previous").read_text(), "previous")
