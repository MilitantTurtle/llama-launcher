from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import app
import setup as first_run


SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}


def _profile(profile_id: str, **extra) -> dict:
    return {
        "id": profile_id,
        "name": profile_id,
        "mode": profile_id,
        "vision": False,
        "reasoning": "on",
        "sampling": dict(SAMPLING),
        **extra,
    }


class StrataFixture:
    """A temporary install: a fake Strata control folder and the prepared files of one Qwen 4 card."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.control = root / "strata" / "control"
        (self.control / "python").mkdir(parents=True)
        (self.control / "python" / "python.exe").write_bytes(b"")
        self.python = self.control / "python" / "python.exe"
        models = root / "models"
        models.mkdir()
        self.shard = models / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        self.ple = models / "Qwen4-35B-A3B-ngram-BF16.gguf"
        self.trunk = models / "trunk40-GSQ-RCO-IQ3_XXS.gguf"
        self.profile_file = models / "expert-profile-40x256.bin"
        for item in (self.shard, self.ple, self.trunk, self.profile_file):
            item.write_bytes(b"GGUF")
        self.mtp = models / "mtp-rt-blk40"
        self.mtp.mkdir()
        (self.mtp / "experts.bin").write_bytes(b"")
        self.pack = root / "packs" / "qwen4-35b-a3b-gsq-rco-iq3_xxs"
        (self.pack / "tokenizer").mkdir(parents=True)
        (self.pack / "native_experts.txt").write_text("", encoding="utf-8")
        (self.pack / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        self.models_path = root / "models.json"

    def card(self, **extra) -> dict:
        return {
            "id": "qwen4",
            "name": "Qwen 4 35B A3B GSQ-RCO",
            "family": "Qwen 4",
            "model_path": str(self.shard),
            "ple_path": str(self.ple),
            "alias": "Qwen4-35B-A3B",
            "quant": "IQ3_XXS",
            "context": 65536,
            "strata": {
                "trunk_path": str(self.trunk),
                "pack_path": str(self.pack),
                "expert_profile": str(self.profile_file),
                "mtp_path": str(self.mtp),
                "model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
            },
            "profiles": [
                _profile("qwen4-thinking"),
                _profile("qwen4-strata-64k", engine="strata", mtp=True),
                _profile("qwen4-strata-instruct", engine="strata", reasoning="off",
                         sampling={**SAMPLING, "top_k": 0, "temperature": 0.7}),
            ],
            **extra,
        }

    def registry(self, *cards: dict) -> app.ModelRegistry:
        self.models_path.write_text(json.dumps({"version": 1, "models": list(cards)}), encoding="utf-8")
        return app.ModelRegistry(self.models_path, app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json"))

    def manager(self, registry: app.ModelRegistry, *, configured: bool = True) -> app.LaunchManager:
        executable = self.root / "llama-server.exe"
        executable.write_bytes(b"")
        config = first_run.build_config(executable)
        config["_server_builds"] = app.load_server_builds(config["server"].get("builds"))
        if configured:
            config["strata"] = {"control_dir": str(self.control)}
        manager = app.LaunchManager.__new__(app.LaunchManager)
        manager.config = config
        manager.registry = registry
        return manager


class StrataRegistryTests(unittest.TestCase):
    def test_strata_card_validates_and_filters_profiles_by_the_chosen_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = StrataFixture(Path(tmp))
            registry = fixture.registry(fixture.card())
            catalog = {item["id"]: item for item in registry.catalog()}
            self.assertEqual(catalog["qwen4-thinking"]["engine"], "llama.cpp")
            self.assertEqual(catalog["qwen4-strata-64k"]["engine"], "strata")
            self.assertTrue(catalog["qwen4-strata-64k"]["mtp_supported"])
            self.assertFalse(catalog["qwen4-thinking"]["mtp_supported"])
            self.assertTrue(catalog["qwen4-thinking"]["strata_available"])
            self.assertEqual(catalog["qwen4-thinking"]["model_engine"], "llama.cpp")
            self.assertEqual([p["id"] for p in registry.launch_menu()[0]["profiles"]], ["qwen4-thinking"])

            registry.update_model_build("qwen4", "strata")
            self.assertEqual(registry.catalog()[0]["model_engine"], "strata")
            self.assertEqual(
                [p["id"] for p in registry.launch_menu()[0]["profiles"]],
                ["qwen4-strata-64k", "qwen4-strata-instruct"],
            )
            registry.update_model_build("qwen4", "default")
            self.assertEqual(registry.catalog()[0]["model_engine"], "llama.cpp")

    def test_strata_profiles_and_engine_need_the_cards_strata_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = StrataFixture(Path(tmp))
            card = fixture.card()
            del card["strata"]
            card["profiles"] = [_profile("qwen4-strata", engine="strata")]
            with self.assertRaises(ValueError):
                fixture.registry(card)

            plain = fixture.card()
            del plain["strata"]
            plain["profiles"] = [_profile("qwen4-thinking")]
            registry = fixture.registry(plain)
            with self.assertRaises(ValueError):
                registry.update_model_build("qwen4", "strata")

            broken = fixture.card()
            broken["strata"]["pack_path"] = str(Path(tmp) / "missing-pack")
            with self.assertRaises(FileNotFoundError):
                fixture.registry(broken)

    def test_strata_is_a_reserved_build_id(self) -> None:
        with self.assertRaises(ValueError):
            app.load_server_builds({"strata": {"label": "x", "executable": "C:/x.exe"}})


class StrataCommandTests(unittest.TestCase):
    def test_strata_profile_builds_a_server_command_and_run_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = StrataFixture(Path(tmp))
            manager = fixture.manager(fixture.registry(fixture.card()))
            command, resolved, details = manager.build_command("qwen4-strata-64k", {"context": 131072})
            self.assertEqual(command[0], str(fixture.python))
            self.assertEqual(command[1:5], ["-m", "serve.server", "--engine", "strata"])
            self.assertEqual(command[command.index("--port") + 1], "8000")
            self.assertEqual(details["engine"], "strata")
            self.assertEqual(details["working_directory"], str(fixture.control))
            run_config = details["strata_config"]
            args = run_config["args"]
            self.assertEqual(args[args.index("--native") + 1], str(fixture.trunk))
            self.assertEqual(args[args.index("--ple-gguf") + 1], str(fixture.ple))
            self.assertEqual(args[args.index("--max-context") + 1], "131072")
            self.assertEqual(run_config["qwen4_mtp"], str(fixture.mtp))
            self.assertEqual(run_config["aliases"], ["Qwen4-35B-A3B"])
            self.assertEqual(run_config["effort"], "high")
            self.assertEqual(run_config["sampling"]["top_k"], 20)
            self.assertTrue(resolved["mtp"])

            _, _, no_mtp = manager.build_command("qwen4-strata-64k", {"mtp": False})
            self.assertNotIn("qwen4_mtp", no_mtp["strata_config"])

            _, _, instruct = manager.build_command("qwen4-strata-instruct")
            self.assertEqual(instruct["strata_config"]["thinking"], "off")
            self.assertEqual(instruct["strata_config"]["effort"], "off")
            self.assertNotIn("top_k", instruct["strata_config"]["sampling"])   # top_k 0 (off) is left to Strata

            llama_command, _, llama_details = manager.build_command("qwen4-thinking")
            self.assertEqual(llama_details.get("engine", "llama.cpp"), "llama.cpp")
            self.assertIn("--model", llama_command)

    def test_strata_launch_needs_a_configured_install(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = StrataFixture(Path(tmp))
            manager = fixture.manager(fixture.registry(fixture.card()), configured=False)
            self.assertEqual(manager.strata_paths(), (None, None))
            with self.assertRaises(FileNotFoundError):
                manager.build_command("qwen4-strata-64k")

    def test_strata_session_is_recovered_by_identity_even_in_llama_mayhem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = StrataFixture(Path(tmp))
            state_path = Path(tmp) / "active-model.json"
            state_path.write_text(json.dumps({
                "version": 1,
                "server_port": 8000,
                "executable": str(fixture.python),
                "current": {
                    "id": "qwen4-strata-64k",
                    "pid": 4321,
                    "port": 8000,
                    "engine": "strata",
                    "process_executable": str(fixture.python),
                    "process_started_marker": 987654,
                    "owned": True,
                },
            }), encoding="utf-8")
            config = {
                "server": {"port": 8000, "executable": str(Path(tmp) / "llama-server.exe")},
                "strata": {"control_dir": str(fixture.control)},
                "llama_mayhem": True,
            }
            with mock.patch.object(app, "ACTIVE_MODEL_PATH", state_path), mock.patch.object(
                app, "listener_pids", return_value=[4321]
            ), mock.patch.object(app, "process_identity_matches", return_value=True), mock.patch.object(
                app.LaunchManager, "_recover_mayhem_session", side_effect=AssertionError("Strata must not be adopted")
            ):
                manager = app.LaunchManager(config, object())
            self.assertIsInstance(manager.process, app.RecoveredProcess)
            self.assertEqual(manager.current["engine"], "strata")
            self.assertTrue(manager.current["recovered"])


class OpenCodeAppTests(unittest.TestCase):
    def test_renamed_opencode_desktop_exe_is_found_beside_the_configured_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "OpenCode"
            folder.mkdir()
            renamed = folder / "opencode-desktop.exe"
            renamed.write_bytes(b"")
            self.assertEqual(app.resolve_opencode_app(str(folder / "OpenCode.exe")), str(renamed))
            self.assertEqual(app.resolve_opencode_app(str(renamed)), str(renamed))
            renamed.unlink()
            self.assertIsNone(app.resolve_opencode_app(str(folder / "OpenCode.exe")))

    def test_setup_keeps_an_existing_strata_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server_dir = root / "llama-bin"
            server_dir.mkdir()
            (server_dir / "llama-server.exe").write_bytes(b"")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"strata": {"control_dir": "C:/Strata/control"}}), encoding="utf-8")
            with mock.patch.object(first_run, "CONFIG_PATH", config_path), mock.patch.object(
                first_run, "MODELS_PATH", root / "models.json"
            ), mock.patch.object(first_run, "SETTINGS_PATH", root / "settings.json"):
                first_run.save_setup(str(server_dir))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["strata"], {"control_dir": "C:/Strata/control"})


if __name__ == "__main__":
    unittest.main()
