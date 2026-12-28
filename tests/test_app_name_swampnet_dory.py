from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import app
import setup as first_run

DORY_FILE = "Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"


def make_builds(root: Path, **extra) -> dict:
    executable = root / "nvidia" / "llama-server.exe"
    executable.parent.mkdir(exist_ok=True)
    executable.write_bytes(b"")
    return {"nvidia": {"label": "NVIDIA Llama (Dory)", "executable": str(executable), "only_files": "dory[._-]?2", **extra}}


@unittest.skipUnless(os.name == "nt", "Windows only")
class OwnExeTests(unittest.TestCase):
    def test_exe_is_made_once_named_and_runs(self) -> None:
        import ownexe

        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(ownexe.works(tmp))
            self.assertTrue(ownexe.make(tmp))
            self.assertFalse(ownexe.make(tmp))
            self.assertTrue(ownexe.works(tmp))
            exe = Path(tmp) / "Scripts" / ownexe.NAME
            shown = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-Item -LiteralPath $env:OWN_EXE).VersionInfo.FileDescription"],
                env={**os.environ, "OWN_EXE": str(exe)}, capture_output=True, text=True, timeout=60,
            ).stdout.strip()
            self.assertEqual(shown, "Local Model Launchpad")

    def test_failure_is_reported_not_raised(self) -> None:
        import ownexe

        with mock.patch.object(ownexe, "make", side_effect=PermissionError("in use")), mock.patch.object(
            ownexe, "works", return_value=False
        ):
            self.assertEqual(ownexe.main(), 1)


class SwampnetTests(unittest.TestCase):
    def test_off_unless_configured_and_absolute(self) -> None:
        for raw in (None, {}, {"app": ""}):
            self.assertIsNone(app.load_swampnet_settings(raw))
        with self.assertRaises(ValueError):
            app.load_swampnet_settings({"app": "Swampnet.bat"})
        self.assertIsNone(app.build_tray_handlers(mock.Mock(), {"_swampnet": None}, None)["open_swampnet"])

    def test_opens_from_the_tray(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            launcher = Path(tmp) / "Swampnet.bat"
            launcher.write_text("", encoding="utf-8")
            opened: list[str] = []
            settings = app.load_swampnet_settings({"app": str(launcher)})
            app.build_tray_handlers(mock.Mock(), {"_swampnet": settings}, None, open_path=opened.append)["open_swampnet"]()
            self.assertEqual(opened, [str(launcher)])
            launcher.unlink()
            with self.assertRaises(FileNotFoundError):
                app.open_swampnet_app(settings, opened.append)


class ReservedBuildTests(unittest.TestCase):
    def test_reserved_build_and_its_files_belong_together(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            builds = app.load_server_builds(make_builds(Path(tmp)))
            app.check_build_for_file(builds, "nvidia", f"C:/models/{DORY_FILE}")
            app.check_build_for_file(builds, "default", "C:/models/Qwen3.5-9B-Q4_K_M.gguf")
            with self.assertRaisesRegex(ValueError, "reserved"):
                app.check_build_for_file(builds, "nvidia", "C:/models/Qwen3.5-9B-Q4_K_M.gguf")
            with self.assertRaisesRegex(ValueError, "needs the NVIDIA"):
                app.check_build_for_file(builds, "default", f"C:/models/{DORY_FILE}")
            with self.assertRaises(ValueError):
                app.load_server_builds(make_builds(Path(tmp), only_files="dory["))

    def test_setup_keeps_other_builds_and_swampnet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "llama-server.exe").write_bytes(b"")
            builds = make_builds(root)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"swampnet": {"app": "C:/Swampnet/Swampnet.bat"}, "server": {"builds": builds}}), encoding="utf-8")
            with mock.patch.object(first_run, "CONFIG_PATH", config_path), mock.patch.object(
                first_run, "MODELS_PATH", root / "models.json"
            ), mock.patch.object(first_run, "SETTINGS_PATH", root / "settings.json"):
                first_run.save_setup(str(root))
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["server"]["builds"], builds)
            self.assertEqual(saved["swampnet"], {"app": "C:/Swampnet/Swampnet.bat"})


class DoryPresetTests(unittest.TestCase):
    def test_adding_dory_brings_its_loops_context_and_memory_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / DORY_FILE
            model_path.write_bytes(b"GGUF")
            models_path = root / "models.json"
            models_path.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
            library = app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH)
            match = library.public_match(str(model_path))
            self.assertEqual(match["id"], "nemotron-labs-dory2-4b")
            registry = app.ModelRegistry(models_path, library)
            registry.add_model({"name": "Dory2.0 4B", "model_path": str(model_path), "preset_id": match["id"], "server_build": "nvidia"})
            items = registry.catalog()
            self.assertEqual([item["recommended"]["context"] for item in items], [32768, 32768, 32768, 65536, 131072])
            self.assertIn("NVIDIA", items[0]["settings_note"])
            self.assertEqual(items[0]["model_file"], DORY_FILE)
            _, agent = registry.resolve(items[-1]["id"])
            self.assertIn("dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:last_loop", agent["extra_args"])
            self.assertEqual(agent["performance"]["gpu_layers"], 999)

    def test_bonsai_2_5_is_not_taken_for_bonsai_2(self) -> None:
        library = app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH)
        self.assertEqual(library.match("C:/m/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")["id"], "ternary-bonsai-2-5-27b")
        self.assertEqual(library.match("C:/m/Ternary-Bonsai-2-27B-PTQ1_0.gguf")["id"], "ternary-bonsai-2-27b")


class RegistryValidationTests(unittest.TestCase):
    def test_mtp_draft_limit_is_checked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "Custom-1B.gguf"
            model_path.write_bytes(b"GGUF")
            models_path = root / "models.json"
            models_path.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
            registry = app.ModelRegistry(models_path, app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH))
            registry.add_model({"name": "Custom", "model_path": str(model_path)})
            data = json.loads(models_path.read_text(encoding="utf-8"))
            data["models"][0]["mtp_draft_n_max"] = 99
            models_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mtp_draft_n_max"):
                registry.reload()


if __name__ == "__main__":
    unittest.main()
