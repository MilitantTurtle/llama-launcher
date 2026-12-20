from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import app
import setup as first_run


class GooseSettingsTests(unittest.TestCase):
    def test_off_unless_configured(self) -> None:
        self.assertIsNone(app.load_goose_settings(None))
        self.assertIsNone(app.load_goose_settings({}))
        self.assertIsNone(app.load_goose_settings({"sync": False, "config_dir": "", "app": ""}))

    def test_sync_needs_a_config_folder(self) -> None:
        with self.assertRaises(ValueError):
            app.load_goose_settings({"sync": True, "config_dir": ""})

    def test_relative_paths_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            app.load_goose_settings({"app": "Goose.exe"})


class GooseSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.yaml = self.dir / "config.yaml"
        self.settings = app.load_goose_settings({"sync": True, "config_dir": str(self.dir)})

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def provider(self) -> dict:
        return json.loads((self.dir / "custom_providers" / "custom_launchpad.json").read_text(encoding="utf-8"))

    def test_other_provider_keeps_config_yaml_untouched(self) -> None:
        self.yaml.write_text("GOOSE_PROVIDER: openai\nGOOSE_MODEL: gpt\n", encoding="utf-8")
        before = self.yaml.read_bytes()
        self.assertTrue(app.sync_goose_config(self.settings, 8000, active_context=131072))
        self.assertEqual(self.yaml.read_bytes(), before)
        provider = self.provider()
        self.assertEqual(provider["base_url"], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(provider["models"], [{"name": "current", "context_limit": 131072}])
        self.assertFalse(provider["requires_auth"])

    def test_context_limit_follows_launches_and_keeps_other_lines(self) -> None:
        self.yaml.write_bytes(
            b'GOOSE_PROVIDER: "custom_launchpad"\r\nGOOSE_MODEL: current\r\nextensions:\r\n  dev:\r\n    GOOSE_CONTEXT_LIMIT: 5\r\n'
        )
        self.assertTrue(app.sync_goose_config(self.settings, 8000, active_context=32768))
        text = self.yaml.read_bytes()
        self.assertTrue(text.startswith(b"GOOSE_CONTEXT_LIMIT: 32768\r\n"))
        self.assertIn(b"    GOOSE_CONTEXT_LIMIT: 5\r\n", text)
        self.assertFalse(app.sync_goose_config(self.settings, 8000, active_context=32768))
        self.assertTrue(app.sync_goose_config(self.settings, 8000, active_context=262144))
        text = self.yaml.read_bytes()
        self.assertEqual(text.count(b"GOOSE_CONTEXT_LIMIT: 262144"), 1)
        self.assertNotIn(b"32768", text)

    def test_idle_keeps_the_last_limit(self) -> None:
        self.yaml.write_text("GOOSE_PROVIDER: custom_launchpad\n", encoding="utf-8")
        app.sync_goose_config(self.settings, 8000, active_context=65536)
        self.assertFalse(app.sync_goose_config(self.settings, 8000, active_context=None))
        self.assertEqual(self.provider()["models"][0]["context_limit"], 65536)
        self.assertIn("GOOSE_CONTEXT_LIMIT: 65536", self.yaml.read_text(encoding="utf-8"))

    def test_missing_folder_or_sync_off_does_nothing(self) -> None:
        self.assertFalse(app.sync_goose_config({"config_dir": str(self.dir / "nope"), "sync": True}, 8000, active_context=1))
        self.assertFalse(app.sync_goose_config({"config_dir": str(self.dir), "sync": False}, 8000, active_context=1))
        self.assertFalse((self.dir / "custom_providers").exists())


class OpenDesktopAppTests(unittest.TestCase):
    def test_open_goose_and_opencode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            goose = Path(tmp) / "Goose.exe"
            goose.write_bytes(b"")
            opencode = Path(tmp) / "opencode-desktop.exe"
            opencode.write_bytes(b"")
            opened: list[str] = []
            settings = app.load_goose_settings({"app": str(goose)})
            self.assertEqual(app.open_goose_app(settings, opened.append), str(goose))
            # an install that still names the pre-rename exe finds the new one
            self.assertEqual(app.open_opencode_app({"app": str(Path(tmp) / "OpenCode.exe")}, opened.append), str(opencode))
            self.assertEqual(opened, [str(goose), str(opencode)])
            with self.assertRaises(FileNotFoundError):
                app.open_goose_app({"app": str(Path(tmp) / "missing.exe")}, opened.append)
            with self.assertRaises(FileNotFoundError):
                app.open_opencode_app(None, opened.append)

    def test_tray_items_only_when_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            goose = Path(tmp) / "Goose.exe"
            goose.write_bytes(b"")
            opened: list[str] = []
            handlers = app.build_tray_handlers(
                mock.Mock(), {"_goose": {"app": str(goose)}, "_opencode": None}, None, open_path=opened.append
            )
            self.assertIsNotNone(handlers["open_goose"])
            self.assertIsNone(handlers["open_opencode"])
            handlers["open_goose"]()
            self.assertEqual(opened, [str(goose)])
            errors: list[str] = []

            def boom(_path: str) -> None:
                raise OSError("boom")

            failing = app.build_tray_handlers(
                mock.Mock(), {"_goose": {"app": str(goose)}, "_opencode": None}, None,
                open_path=boom, notify=lambda title, message, error=False: errors.append(title),
            )
            failing["open_goose"]()
            self.assertEqual(errors, ["Goose failed"])
            none = app.build_tray_handlers(mock.Mock(), {"_goose": None, "_opencode": None}, None)
            self.assertIsNone(none["open_goose"])

    def test_setup_keeps_an_existing_goose_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server_dir = root / "llama-bin"
            server_dir.mkdir()
            (server_dir / "llama-server.exe").write_bytes(b"")
            config_path = root / "config.json"
            goose = {"sync": True, "config_dir": "C:/Goose/config", "app": "C:/Goose/Goose.exe"}
            config_path.write_text(json.dumps({"goose": goose}), encoding="utf-8")
            with mock.patch.object(first_run, "CONFIG_PATH", config_path), mock.patch.object(
                first_run, "MODELS_PATH", root / "models.json"
            ), mock.patch.object(first_run, "SETTINGS_PATH", root / "settings.json"):
                first_run.save_setup(str(server_dir))
            self.assertEqual(json.loads(config_path.read_text(encoding="utf-8"))["goose"], goose)


if __name__ == "__main__":
    unittest.main()
