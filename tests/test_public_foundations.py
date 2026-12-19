from __future__ import annotations

import base64
import ipaddress
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import app
import setup as first_run


class PasswordTests(unittest.TestCase):
    def test_setup_hash_is_accepted_by_application(self) -> None:
        encoded = first_run.hash_password("correct horse battery staple", salt=b"0123456789abcdef")
        self.assertTrue(app.password_matches("correct horse battery staple", encoded))
        self.assertFalse(app.password_matches("wrong", encoded))
        self.assertNotIn("correct horse", encoded)


class SetupTests(unittest.TestCase):
    def test_device_list_parser_accepts_llama_cpp_output(self) -> None:
        output = """Available devices:
          CUDA0: NVIDIA GeForce RTX 3060 Ti (8191 MiB)
          Vulkan0: AMD Radeon Graphics (4096 MiB)
        """
        self.assertEqual(
            first_run.parse_device_list(output),
            [
                ("CUDA0", "NVIDIA GeForce RTX 3060 Ti (8191 MiB)"),
                ("Vulkan0", "AMD Radeon Graphics (4096 MiB)"),
            ],
        )

    def test_first_run_writes_portable_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            server_dir = root / "llama-bin"
            server_dir.mkdir()
            executable = server_dir / "llama-server.exe"
            executable.write_bytes(b"")
            config_path = root / "config.json"
            models_path = root / "models.json"
            with mock.patch.object(first_run, "CONFIG_PATH", config_path), mock.patch.object(
                first_run, "MODELS_PATH", models_path
            ):
                first_run.save_setup(str(server_dir))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            models = json.loads(models_path.read_text(encoding="utf-8"))
            self.assertEqual(config["host"], "0.0.0.0")
            self.assertEqual(config["server"]["host"], "0.0.0.0")
            self.assertEqual(
                Path(config["server"]["executable"]).resolve(), executable.resolve()
            )
            self.assertIn("192.168.0.0/16", config["allowed_networks"])
            self.assertFalse(config["authentication"]["enabled"])
            self.assertEqual(config["server"]["device"], "auto")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", config["environment"])
            self.assertEqual(models, {"version": 1, "models": []})

    def test_cpu_selection_disables_gpu_layers(self) -> None:
        config = first_run.build_config(Path("llama-server.exe"), device="none")
        self.assertEqual(config["server"]["device"], "none")
        self.assertEqual(config["server"]["gpu_layers"], 0)

    def test_login_requires_both_fields(self) -> None:
        with self.assertRaises(ValueError):
            first_run.build_config(Path("llama-server.exe"), username="someone", password="")


class SafetyTests(unittest.TestCase):
    @staticmethod
    def service_config(root: Path) -> dict:
        return {
            "openwebui_root": str(root),
            "openwebui_url": "http://127.0.0.1:8181",
            "openterminal_url": "http://127.0.0.1:8765",
            "librechat_root": str(root),
            "librechat_url": "http://127.0.0.1:3080",
            "vane_url": "http://127.0.0.1:32761",
        }

    def test_mutex_identity_is_stable_and_install_specific(self) -> None:
        first = app.instance_mutex_name(Path("C:/Launchpad/Public"))
        same = app.instance_mutex_name(Path("c:/launchpad/public"))
        other = app.instance_mutex_name(Path("C:/Launchpad/Other"))
        self.assertEqual(first, same)
        self.assertNotEqual(first, other)
        self.assertTrue(first.startswith("Local\\LocalModelLaunchpad-"))

    def test_existing_settings_default_llama_mayhem_off(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / "llama-server.exe"
            executable.write_bytes(b"")
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "openwebui_enabled": False,
                        "openwebui_root": str(root),
                        "openwebui_url": "http://127.0.0.1:8181",
                        "openterminal_url": "http://127.0.0.1:8765",
                        "vane_enabled": False,
                        "vane_url": "http://127.0.0.1:32761",
                        "llama_server_executable": str(executable),
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.object(app, "SETTINGS_PATH", settings_path):
                settings = app.load_user_settings(str(executable))
            self.assertFalse(settings["llama_mayhem"])
            self.assertEqual(settings["librechat_url"], "http://127.0.0.1:3080")
            self.assertEqual(Path(settings["librechat_root"]), app.DEFAULT_LIBRECHAT_ROOT)

    def test_librechat_service_uses_configured_script_port_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            definitions = app.service_definitions(self.service_config(root))
            librechat = definitions["librechat"]
            self.assertEqual(librechat["script"], root / "Start-LibreChat.ps1")
            self.assertEqual(librechat["working_directory"], root)
            self.assertEqual(librechat["port"], 3080)
            self.assertEqual(librechat["health_url"], "http://127.0.0.1:3080")
            self.assertEqual(librechat["stdout"], root / "logs" / "librechat-launchpad.out.log")

    def test_display_name_cannot_spoof_a_preset_match(self) -> None:
        library = app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH)
        self.assertIsNone(library.match("C:/models/unrelated.gguf", name="Qwen3.5 9B"))
        self.assertEqual(library.match("C:/models/Qwen3.5-9B-Q4_K_M.gguf")["id"], "qwen35-9b")

    def test_agentcpm_explore_uses_an_explicit_base_model_reference(self) -> None:
        library = app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH)
        match = library.match("C:/models/AgentCPM-Explore.Q4_K_M.gguf")
        self.assertEqual(match["id"], "agentcpm-explore")
        self.assertEqual(match["preset_status"], "reference")

    def test_gemma4_e4b_offers_explicit_thinking_modes(self) -> None:
        library = app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH)
        match = library.match("C:/models/gemma-4-E4B_q4_0-it.gguf")
        self.assertEqual(match["id"], "gemma4-e4b")
        self.assertNotEqual(match.get("preset_status"), "reference")
        profiles = {profile["name"]: profile for profile in match["profiles"]}
        self.assertEqual(set(profiles), {"Thinking", "Non-Thinking"})
        self.assertEqual(profiles["Thinking"]["reasoning"], "on")
        self.assertEqual(
            profiles["Thinking"]["generation"],
            {"reasoning_budget": -1, "reasoning_preserve": "off"},
        )
        self.assertEqual(profiles["Non-Thinking"]["reasoning"], "off")
        self.assertEqual(
            profiles["Non-Thinking"]["generation"],
            {"reasoning_budget": 0, "reasoning_preserve": "off"},
        )
        for profile in profiles.values():
            self.assertEqual(
                profile["sampling"],
                {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
            )

    def test_peppx_ornith_uncensored_uses_base_ornith_defaults(self) -> None:
        library = app.ModelCardPresetLibrary(app.PRESET_LIBRARY_PATH)
        uncensored = library.match("C:/models/ornith-9b-uncensored-Q4_K_M.gguf")
        versioned = library.match("C:/models/Ornith-1.0-9B-Uncensored-Q8_0.gguf")
        base = library.match("C:/models/Ornith-1.0-9B-Q6_K.gguf")
        self.assertEqual(uncensored["id"], "ornith10-9b-uncensored-peppx")
        self.assertEqual(versioned["id"], "ornith10-9b-uncensored-peppx")
        self.assertEqual(base["id"], "ornith10")
        self.assertEqual(uncensored["preset_status"], "reference")
        self.assertEqual(uncensored["profiles"][0]["mode"], base["profiles"][0]["mode"])
        self.assertEqual(uncensored["profiles"][0]["reasoning"], base["profiles"][0]["reasoning"])
        expected_sampling = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
        }
        self.assertEqual(base["profiles"][0]["sampling"], expected_sampling)
        self.assertEqual(uncensored["profiles"][0]["sampling"], expected_sampling)
        general_sampling = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.0,
        }
        self.assertEqual([profile["name"] for profile in base["profiles"]], ["Recommended", "General Thinking"])
        self.assertEqual(
            [profile["name"] for profile in uncensored["profiles"]],
            ["Base Ornith Reference", "General Thinking Reference"],
        )
        self.assertEqual(base["profiles"][1]["mode"], "Reasoning / General")
        self.assertEqual(base["profiles"][1]["reasoning"], "on")
        self.assertEqual(base["profiles"][1]["sampling"], general_sampling)
        self.assertEqual(uncensored["profiles"][1]["mode"], base["profiles"][1]["mode"])
        self.assertEqual(uncensored["profiles"][1]["reasoning"], base["profiles"][1]["reasoning"])
        self.assertEqual(uncensored["profiles"][1]["sampling"], general_sampling)

    def test_native_file_picker_is_restricted_to_local_machine_addresses(self) -> None:
        self.assertTrue(app.is_local_machine_address("127.0.0.1"))
        self.assertTrue(app.is_local_machine_address("::1"))
        self.assertTrue(app.is_local_machine_address("::ffff:127.0.0.1"))
        self.assertFalse(app.is_local_machine_address("203.0.113.10"))

    def test_native_file_picker_uses_the_accepted_connection_endpoints(self) -> None:
        with mock.patch.object(app.socket, "getaddrinfo", side_effect=OSError("unavailable")):
            self.assertTrue(
                app.is_local_machine_address("192.168.1.160", "192.168.1.160")
            )
            self.assertTrue(
                app.is_local_machine_address("::ffff:192.168.1.160", "192.168.1.160")
            )
            self.assertFalse(
                app.is_local_machine_address("192.168.1.181", "192.168.1.160")
            )

    def test_request_handler_passes_its_local_connection_endpoint(self) -> None:
        handler = object.__new__(app.RequestHandler)
        handler.client_address = ("192.168.1.160", 50000)
        handler.connection = mock.Mock()
        handler.connection.getsockname.return_value = ("192.168.1.160", 8766)
        with mock.patch.object(app.socket, "getaddrinfo", side_effect=OSError("unavailable")):
            self.assertTrue(handler._client_is_local_machine())

    def test_registered_model_directory_uses_common_existing_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "publisher-a" / "model-a.gguf"
            second = root / "publisher-b" / "model-b.gguf"
            first.parent.mkdir()
            second.parent.mkdir()
            registry = mock.Mock()
            registry.lock = threading.RLock()
            registry.data = {
                "models": [
                    {"model_path": str(first)},
                    {"model_path": str(second)},
                ]
            }
            self.assertEqual(app.registered_model_directory(registry), root.resolve())

    def test_restart_of_unowned_optional_service_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "managed-services.json"
            with mock.patch.object(app, "MANAGED_SERVICES_PATH", state_path), mock.patch.object(
                app, "listener_pids", return_value=[4321]
            ), mock.patch.object(app.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "not started by this Launchpad"):
                    app.control_service(self.service_config(root), "openwebui", "restart")
            run.assert_not_called()

    def test_llama_mayhem_allows_stopping_an_unowned_optional_service(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {**self.service_config(root), "llama_mayhem": True}
            expected = {"id": "openwebui", "live": False}
            with mock.patch.object(app, "validated_managed_service_record", return_value=None), mock.patch.object(
                app, "load_managed_service_state", return_value={"version": 1, "services": {}}
            ), mock.patch.object(app, "listener_pids", return_value=[4321]), mock.patch.object(
                app, "stop_service_listeners", return_value=[4321]
            ) as stop, mock.patch.object(app, "update_managed_service_record") as update, mock.patch.object(
                app, "service_status", return_value={"openwebui": expected}
            ):
                result = app.control_service(config, "openwebui", "stop")
            self.assertEqual(result, expected)
            stop.assert_called_once()
            update.assert_called_once_with("openwebui", None)

    def test_llama_mayhem_force_stops_every_service_listener(self) -> None:
        spec = {"name": "OpenWebUI", "port": 8181}
        completed = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch.object(app, "listener_pids", side_effect=[[4321, 5432], [], []]), mock.patch.object(
            app.subprocess, "run", return_value=completed
        ) as run:
            stopped = app.stop_service_listeners(spec)
        self.assertEqual(stopped, [4321, 5432])
        self.assertEqual(
            [call.args[0][:3] for call in run.call_args_list],
            [["taskkill", "/PID", "4321"], ["taskkill", "/PID", "5432"]],
        )

    def test_process_identity_requires_matching_executable_and_start_marker(self) -> None:
        expected = {"executable": "C:/service.exe", "created": 987654}
        with mock.patch.object(app, "same_executable", return_value=True), mock.patch.object(
            app, "process_creation_marker", return_value=987654
        ):
            self.assertTrue(app.process_identity_matches(4321, expected))
        with mock.patch.object(app, "same_executable", return_value=True), mock.patch.object(
            app, "process_creation_marker", return_value=987655
        ):
            self.assertFalse(app.process_identity_matches(4321, expected))

    def test_managed_service_stop_targets_only_recorded_process_tree(self) -> None:
        spec = {"name": "OpenWebUI", "port": 8181}
        record = {
            "listener": {"pid": 4321, "executable": "C:/service.exe", "created": 987654}
        }
        completed = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch.object(app, "listener_pids", side_effect=[[4321], [], []]), mock.patch.object(
            app, "process_identity_matches", return_value=True
        ), mock.patch.object(app.subprocess, "run", return_value=completed) as run, mock.patch.object(
            app, "update_managed_service_record"
        ) as update:
            app.stop_managed_service("openwebui", spec, record)
        self.assertEqual(run.call_args.args[0][:3], ["taskkill", "/PID", "4321"])
        update.assert_called_once_with("openwebui", None)

    def test_stale_model_state_is_discarded_not_adopted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "active-model.json"
            state_path.write_text('{"current":{"pid":1234}}', encoding="utf-8")
            with mock.patch.object(app, "ACTIVE_MODEL_PATH", state_path):
                manager = app.LaunchManager({"server": {"port": 8000, "executable": "llama-server.exe"}}, object())
            self.assertIsNone(manager.process)
            self.assertFalse(state_path.exists())

    def test_verified_model_state_is_recovered_after_launcher_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "active-model.json"
            state_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "server_port": 8000,
                        "executable": "C:/llama-server.exe",
                        "current": {
                            "id": "model-default",
                            "pid": 4321,
                            "port": 8000,
                            "process_executable": "C:/llama-server.exe",
                            "process_started_marker": 987654,
                            "owned": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = {"server": {"port": 8000, "executable": "C:/llama-server.exe"}}
            with mock.patch.object(app, "ACTIVE_MODEL_PATH", state_path), mock.patch.object(
                app, "listener_pids", return_value=[4321]
            ), mock.patch.object(app, "process_identity_matches", return_value=True):
                manager = app.LaunchManager(config, object())
            self.assertIsInstance(manager.process, app.RecoveredProcess)
            self.assertEqual(manager.process.pid, 4321)
            self.assertTrue(manager.current["recovered"])

    def test_llama_mayhem_discovers_and_adopts_an_external_llama_server(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_path = root / "active-model.json"
            config = {
                "llama_mayhem": True,
                "server": {"port": 8000, "executable": "C:/llama-server.exe"},
            }
            with mock.patch.object(app, "ACTIVE_MODEL_PATH", state_path), mock.patch.object(
                app, "LOG_DIR", root
            ), mock.patch.object(app, "llama_server_process_ids", return_value=[4321]), mock.patch.object(
                app, "listening_ports_by_pid", return_value={4321: [8000]}
            ), mock.patch.object(app, "same_executable", return_value=False), mock.patch.object(
                app, "process_image_path", return_value="D:/other/llama-server.exe"
            ), mock.patch.object(app, "process_creation_marker", return_value=987654):
                manager = app.LaunchManager(config, object())
            self.assertIsInstance(manager.process, app.RecoveredProcess)
            self.assertEqual(manager.process.pid, 4321)
            self.assertTrue(manager.current["external"])
            self.assertFalse(manager.current["owned"])
            self.assertEqual(manager.current["port"], 8000)

    def test_stop_refuses_an_unowned_process_without_taskkill(self) -> None:
        manager = app.LaunchManager.__new__(app.LaunchManager)
        manager.lock = threading.RLock()
        manager.process = mock.Mock()
        manager.process.poll.return_value = None
        manager.current = {"pid": 1234, "owned": False}
        manager.last = None
        manager.log_handle = None
        manager.config = {"server": {"executable": "C:/llama-server.exe"}}
        with mock.patch.object(app.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "not started by this Launchpad"):
                manager.stop()
        run.assert_not_called()

    def test_llama_mayhem_stops_an_unowned_model_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manager = app.LaunchManager.__new__(app.LaunchManager)
            manager.lock = threading.RLock()
            manager.process = mock.Mock()
            manager.process.pid = 1234
            manager.process.poll.return_value = None
            manager.process.wait.return_value = 0
            manager.process.returncode = 0
            manager.current = {"pid": 1234, "owned": False, "id": None}
            manager.last = None
            manager.log_handle = None
            manager.config = {
                "llama_mayhem": True,
                "server": {"executable": "C:/llama-server.exe"},
            }
            completed = mock.Mock(returncode=0, stdout="", stderr="")
            with mock.patch.object(app, "ACTIVE_MODEL_PATH", Path(temporary) / "active-model.json"), mock.patch.object(
                app.subprocess, "run", return_value=completed
            ) as run:
                result = manager.stop()
            self.assertEqual(result["status"], "idle")
            self.assertEqual(run.call_args.args[0][:3], ["taskkill", "/PID", "1234"])
            self.assertIsNone(manager.process)

    def test_disabling_llama_mayhem_detaches_without_stopping_an_unowned_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manager = app.LaunchManager.__new__(app.LaunchManager)
            manager.lock = threading.RLock()
            manager.process = mock.Mock()
            manager.current = {"pid": 1234, "owned": False}
            manager.last = None
            manager.log_handle = None
            manager.config = {"llama_mayhem": True}
            manager._last_discovery = 1.0
            with mock.patch.object(app, "ACTIVE_MODEL_PATH", Path(temporary) / "active-model.json"):
                manager.set_llama_mayhem(False)
            self.assertFalse(manager.config["llama_mayhem"])
            self.assertIsNone(manager.process)
            self.assertIsNone(manager.current)

    def test_auto_device_omits_device_argument(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "model.gguf"
            model_path.write_bytes(b"")
            model = {
                "id": "model",
                "name": "Model",
                "alias": "model",
                "model_path": str(model_path),
                "context": 2048,
            }
            profile = {
                "id": "model-default",
                "name": "Default",
                "mode": "Instruct",
                "vision": False,
                "reasoning": "auto",
                "sampling": dict(app.DEFAULT_SAMPLING),
            }
            registry = mock.Mock()
            registry.resolve.return_value = (model, profile)
            manager = app.LaunchManager.__new__(app.LaunchManager)
            manager.registry = registry
            manager.config = first_run.build_config(Path("llama-server.exe"), device="auto")
            command, _, _ = manager.build_command("model-default")
            self.assertNotIn("--device", command)


class AuthenticationHTTPTests(unittest.TestCase):
    def test_http_basic_gate_challenges_then_accepts_valid_credentials(self) -> None:
        encoded = app.password_hash("lan-password", salt=b"0123456789abcdef")
        config = {
            "_networks": [ipaddress.ip_network("127.0.0.0/8")],
            "authentication": {"enabled": True, "username": "lan-user", "password_hash": encoded},
        }
        server = app.LauncherHTTPServer(("127.0.0.1", 0), app.RequestHandler, config, None, None, "token")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        try:
            with self.assertRaises(HTTPError) as denied:
                urlopen(url, timeout=3)
            self.assertEqual(denied.exception.code, 401)
            credentials = base64.b64encode(b"lan-user:lan-password").decode("ascii")
            request = Request(url, headers={"Authorization": f"Basic {credentials}"})
            with urlopen(request, timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b"Local Model Launchpad", response.read())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_file_picker_route_requires_token_and_local_client(self) -> None:
        config = {
            "_networks": [ipaddress.ip_network("127.0.0.0/8")],
            "authentication": {"enabled": False},
        }
        registry = mock.Mock()
        registry.lock = threading.RLock()
        registry.data = {"models": []}
        server = app.LauncherHTTPServer(("127.0.0.1", 0), app.RequestHandler, config, registry, None, "token")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/api/file-picker"
        body = json.dumps({"kind": "model", "initial_path": ""}).encode("utf-8")

        def picker_request(token: str = "") -> Request:
            headers = {"Content-Type": "application/json"}
            if token:
                headers["X-Launcher-Token"] = token
            return Request(url, data=body, headers=headers, method="POST")

        try:
            with self.assertRaises(HTTPError) as missing_token:
                urlopen(picker_request(), timeout=3)
            self.assertEqual(missing_token.exception.code, 403)

            with mock.patch.object(app.RequestHandler, "_client_is_local_machine", return_value=False), mock.patch.object(
                app, "choose_gguf_file"
            ) as picker:
                with self.assertRaises(HTTPError) as remote_client:
                    urlopen(picker_request("token"), timeout=3)
                self.assertEqual(remote_client.exception.code, 403)
                picker.assert_not_called()

            with mock.patch.object(app.RequestHandler, "_client_is_local_machine", return_value=True), mock.patch.object(
                app, "choose_gguf_file", return_value="C:\\Models\\model.gguf"
            ) as picker:
                with urlopen(picker_request("token"), timeout=3) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(json.loads(response.read()), {"path": "C:\\Models\\model.gguf"})
                picker.assert_called_once()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


def _write_synthetic_gguf(
    path: Path,
    *,
    architecture: str = "qwen3moe",
    context_length: int = 262144,
    split_count: int = 2,
    nextn_layers: int = 1,
    ple_layers: int = 1,
) -> None:
    def kv_str(key: str, val: str) -> bytes:
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb

    def kv_u32(key: str, val: int) -> bytes:
        kb = key.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)

    entries = [
        kv_str("general.architecture", architecture),
        kv_u32(f"{architecture}.context_length", context_length),
        kv_u32("split.count", split_count),
        kv_u32(f"{architecture}.nextn_predict_layers", nextn_layers),
        kv_u32(f"{architecture}.ple.layers", ple_layers),
    ]
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, 0, len(entries)))
        for entry in entries:
            handle.write(entry)


class PresetAndRuntimeFeatureTests(unittest.TestCase):
    def test_bundled_preset_library_includes_qwen4_qwen38_and_ternary_bonsai(self) -> None:
        library = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
        ids = {entry["id"] for entry in library.entries}
        self.assertGreaterEqual(len(library.entries), 57)
        self.assertTrue({"qwen4-35b-a3b", "qwen38-27b", "ternary-bonsai-2-27b"}.issubset(ids))
        self.assertEqual(library.match("C:/models/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf")["id"], "qwen4-35b-a3b")
        self.assertEqual(library.match("C:/models/Qwen3.8-27B-Q4_K_M.gguf")["id"], "qwen38-27b")
        self.assertEqual(library.match("C:/models/Ternary-Bonsai-2-27B-PTQ1_0.gguf")["id"], "ternary-bonsai-2-27b")

    def test_bundled_preset_library_includes_december_2026_small_models(self) -> None:
        library = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
        expected = {
            "C:/models/Ornith-1.5-9B-Q6_K.gguf": "ornith15-9b",
            "C:/models/Nanbeige4.3-3B-Q6_K.gguf": "nanbeige43-3b",
            "C:/models/MiniCPM5-2B-Q8_0.gguf": "minicpm5-2b",
            "C:/models/LFM3-1.7B-Q8_0.gguf": "lfm3-1-7b",
            "C:/models/K2-Horizon-7B-Q6_K.gguf": "k2-horizon-7b",
        }
        for path, entry_id in expected.items():
            self.assertEqual(library.match(path)["id"], entry_id, path)
        # Older siblings keep their own entries.
        self.assertEqual(library.match("C:/models/Ornith-1.0-9B-Q4_K_M.gguf")["id"], "ornith10")
        self.assertEqual(library.match("C:/models/MiniCPM5-1B-Q8_0.gguf")["id"], "minicpm5-1b")
        nanbeige = {profile["name"]: profile for profile in library.get("nanbeige43-3b")["profiles"]}
        self.assertEqual(nanbeige["Agentic / Tool Use"]["generation"]["reasoning_preserve"], "on")
        self.assertEqual(nanbeige["Reasoning / Chat"]["generation"]["reasoning_preserve"], "off")

    def test_no_mmap_args_adapts_to_llama_cpp_v1_load_mode(self) -> None:
        with mock.patch.object(app, "server_help_text", return_value="--load-mode <mode>  default: mmap"):
            self.assertEqual(app.no_mmap_args("llama-server.exe"), ["--load-mode", "none"])
        with mock.patch.object(app, "server_help_text", return_value="--no-mmap  disable mmap"):
            self.assertEqual(app.no_mmap_args("llama-server.exe"), ["--no-mmap"])

    def test_server_builds_ple_and_mtp_command_generation_and_build_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_exe = root / "stock" / "llama-server.exe"
            prism_exe = root / "prism" / "llama-server.exe"
            default_exe.parent.mkdir()
            prism_exe.parent.mkdir()
            default_exe.write_text("", encoding="utf-8")
            prism_exe.write_text("", encoding="utf-8")

            model_file = root / "Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf"
            ple_file = root / "Qwen4-35B-A3B-ngram-BF16.gguf"
            model_file.write_bytes(b"GGUF")
            ple_file.write_bytes(b"GGUF")

            models_path = root / "models.json"
            models_path.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
            preset_lib = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
            registry = app.ModelRegistry(models_path, preset_lib)
            created = registry.add_model({
                "name": "Qwen 4 35B A3B GSQ",
                "family": "Qwen 4",
                "model_path": str(model_file),
                "ple_path": str(ple_file),
                "quant": "IQ3_XXS",
                "mtp_supported": True,
                "defaults": {
                    "context": 65536,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 0.0,
                    "repeat_penalty": 1.0,
                },
            })
            profile_id = created["id"]
            self.assertEqual(created["ple"], ple_file.name)
            self.assertTrue(created["mtp_supported"])

            config = first_run.build_config(default_exe, prismml_executable=prism_exe)
            config["_server_builds"] = app.load_server_builds(config["server"].get("builds"))
            manager = app.LaunchManager.__new__(app.LaunchManager)
            manager.config = config
            manager.registry = registry

            with mock.patch.object(app, "server_help_text", return_value="--load-mode"):
                cmd, resolved, details = manager.build_command(profile_id, {"mtp": True})
            self.assertEqual(cmd[0], str(default_exe))
            self.assertIn("--ple", cmd)
            self.assertEqual(cmd[cmd.index("--ple") + 1], str(ple_file))
            self.assertIn("--spec-type", cmd)
            self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "3")
            self.assertTrue(resolved["mtp"])
            self.assertEqual(details["server_build"], "default")

            updated = registry.update_model_build(created["model_id"], "prismml")
            self.assertEqual(updated["server_build"], "prismml")
            cmd_prism, _, details_prism = manager.build_command(profile_id)
            self.assertEqual(cmd_prism[0], str(prism_exe))
            self.assertEqual(details_prism["server_build"], "prismml")

            dense_file = root / "Dense-Model-Q4_K_M.gguf"
            dense_file.write_bytes(b"GGUF")
            dense_created = registry.add_model({"name": "Dense Test", "model_path": str(dense_file)})
            with self.assertRaises(ValueError):
                manager.build_command(dense_created["id"], {"mtp": True})


class AdvisorInspectAndOpenCodeTests(unittest.TestCase):
    def test_recommend_quants_and_gguf_inspection(self) -> None:
        rec = app.recommend_quants_for_system(
            8192,
            32768,
            params_b=35.0,
            active_params_b=3.0,
            context_tokens=65536,
        )
        self.assertIn("8 GB VRAM", rec["tier"])
        self.assertIsNotNone(rec["best_pick"])
        self.assertEqual(rec["best_pick"]["placement"], "moe_offload")
        self.assertIn("Q4_K_M", rec["best_pick"]["quant"])
        q6 = next(e for e in rec["evaluations"] if e["quant"] == "Q6_K")
        self.assertEqual(q6["placement"], "moe_offload_tight")
        self.assertTrue(any(p["quant"].startswith("PTQ1_0") for p in rec["evaluations"]))

        with mock.patch.object(first_run, "detect_nvidia_vram_mib", return_value=(8192, ["RTX 3060 Ti (8.0 GiB)"])), mock.patch.object(
            first_run, "detect_system_memory_mib", return_value=32768
        ):
            report = first_run.quant_recommendation_report()
            self.assertIn("8 GB VRAM", report["tier"])
            self.assertIn("llama_cpp_releases", report["links"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = root / "Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf"
            ple = root / "Qwen4-35B-A3B-ngram-BF16.gguf"
            _write_synthetic_gguf(shard1)
            ple.write_bytes(b"GGUF")

            hw = {"vram_total_mib": 8192, "ram_total_mib": 32768}
            info_no_ple = app.inspect_gguf_target(str(shard1), hardware=hw)
            self.assertEqual(info_no_ple["architecture"], "qwen3moe")
            self.assertEqual(info_no_ple["context_length"], 262144)
            self.assertTrue(info_no_ple["has_mtp"])
            self.assertEqual(info_no_ple["missing_shards"], ["Qwen4-35B-A3B-IQ3_XXS-00002-of-00002.gguf"])
            self.assertTrue(info_no_ple["needs_ple"])

            info_with_ple = app.inspect_gguf_target(str(shard1), ple_path=str(ple), hardware=hw)
            self.assertFalse(info_with_ple["needs_ple"])
            self.assertEqual(info_with_ple["ple_bytes"], 4)

    def test_advisor_and_inspect_gguf_http_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "Test-8B-Q4_K_M.gguf"
            _write_synthetic_gguf(model_file, architecture="qwen3", context_length=32768, split_count=1, nextn_layers=0, ple_layers=0)
            config = {
                "_networks": [ipaddress.ip_network("127.0.0.0/8")],
                "authentication": {"enabled": False},
                "server": {"executable": "C:/missing/llama-server.exe", "port": 8000},
            }
            server = app.LauncherHTTPServer(("127.0.0.1", 0), app.RequestHandler, config, None, None, "token")
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                with mock.patch.object(
                    app,
                    "detect_hardware_profile",
                    return_value={"cpu": "Test CPU", "ram_total_mib": 32768, "ram_avail_mib": 24000, "vram_total_mib": 8192, "vram_free_mib": 7800, "gpus": [], "devices": [], "runtime": {}},
                ):
                    with urlopen(f"{base}/api/advisor?params_b=35&active_params_b=3&context=65536", timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        body = json.loads(resp.read())
                        self.assertEqual(body["hardware"]["cpu"], "Test CPU")
                        self.assertEqual(body["recommendations"]["best_pick"]["placement"], "moe_offload")
                        self.assertIn("runtimes", body["guide"])
                with mock.patch.object(app, "system_resources", return_value={"ram": {"total_mib": 32768, "used_mib": 8000}, "vram": {"total_mib": 8192, "used_mib": 400}}):
                    from urllib.parse import quote
                    with urlopen(f"{base}/api/inspect-gguf?model_path={quote(str(model_file))}", timeout=3) as resp:
                        self.assertEqual(resp.status, 200)
                        info = json.loads(resp.read())
                        self.assertEqual(info["architecture"], "qwen3")
                        self.assertEqual(info["fit_status"], "full_gpu")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

    def test_opencode_sync_tracks_active_or_max_context_and_preserves_jsonc_comments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            oc_path = Path(tmp) / "opencode.json"
            oc_path.write_text(json.dumps({"model": "launchpad/current", "provider": {"other": {"name": "Keep"}}}), encoding="utf-8")
            models = [
                {"name": "Small 9B", "alias": "small-9b", "context": 32000},
                {"name": "Qwen 4 35B", "alias": "qwen-4-35b", "context": 65536},
            ]
            opencode = {"sync": True, "config_path": oc_path, "app": ""}

            self.assertTrue(app.sync_opencode_config(opencode, models, 8000))
            written = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertIn("other", written["provider"])
            self.assertEqual(written["provider"]["launchpad"]["models"]["current"]["limit"], {"context": 65536, "output": 32768})

            self.assertTrue(app.sync_opencode_config(opencode, models, 8000, active_context=16384))
            written2 = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertEqual(written2["provider"]["launchpad"]["models"]["current"]["limit"], {"context": 16384, "output": 8192})
            self.assertTrue(oc_path.with_name("opencode.json.launchpad-original").is_file())

            jsonc_path = Path(tmp) / "opencode.jsonc"
            raw_jsonc = (
                "// User top comment\n"
                "{\n"
                "  /* Block { \"ignored\": true } comment */\n"
                "  \"model\": \"launchpad/current\",\n"
                "  \"provider\": {\n"
                "    \"other\": {\n"
                "      \"name\": \"Keep\",\n"
                "      \"baseURL\": \"https://example.com//v1\", // url with slashes\n"
                "    }, // keep other provider trailing comma\n"
                "  },\n"
                "}\n"
            )
            jsonc_path.write_text(raw_jsonc, encoding="utf-8")
            jsonc_cfg = {"sync": True, "config_path": jsonc_path, "app": ""}
            self.assertTrue(app.sync_opencode_config(jsonc_cfg, models, 8000))
            synced_jsonc = jsonc_path.read_text(encoding="utf-8")
            self.assertIn("// User top comment", synced_jsonc)
            self.assertIn("/* Block { \"ignored\": true } comment */", synced_jsonc)
            self.assertIn("// keep other provider trailing comma", synced_jsonc)
            self.assertIn("// url with slashes", synced_jsonc)
            parsed_jsonc = json.loads(app.strip_jsonc(synced_jsonc)[0])
            self.assertEqual(parsed_jsonc["provider"]["other"]["baseURL"], "https://example.com//v1")
            self.assertEqual(parsed_jsonc["provider"]["launchpad"]["models"]["current"]["limit"], {"context": 65536, "output": 32768})
            self.assertFalse(app.sync_opencode_config(jsonc_cfg, models, 8000))

            # Updating existing launchpad section in JSONC preserves comments while updating active context
            self.assertTrue(app.sync_opencode_config(jsonc_cfg, models, 8000, active_context=32768))
            updated_jsonc = jsonc_path.read_text(encoding="utf-8")
            self.assertIn("// keep other provider trailing comma", updated_jsonc)
            parsed_updated = json.loads(app.strip_jsonc(updated_jsonc)[0])
            self.assertEqual(parsed_updated["provider"]["launchpad"]["models"]["current"]["limit"], {"context": 32768, "output": 16384})

            # Missing provider key + CRLF + comment on same line without comma yet
            no_provider_jsonc = Path(tmp) / "no-provider.jsonc"
            crlf_raw = "// header\r\n{\r\n  \"model\": \"launchpad/current\" // inline note\r\n}\r\n"
            with no_provider_jsonc.open("w", encoding="utf-8", newline="") as handle:
                handle.write(crlf_raw)
            self.assertTrue(app.sync_opencode_config({"sync": True, "config_path": no_provider_jsonc, "app": ""}, models, 8000))
            with no_provider_jsonc.open("r", encoding="utf-8", newline="") as handle:
                crlf_synced = handle.read()
            self.assertIn("\r\n", crlf_synced)
            self.assertIn("// header\r\n", crlf_synced)
            self.assertIn(", // inline note", crlf_synced)
            parsed_crlf = json.loads(app.strip_jsonc(crlf_synced)[0])
            self.assertEqual(parsed_crlf["provider"]["launchpad"]["models"]["current"]["limit"], {"context": 65536, "output": 32768})

            # Malformed JSONC is skipped safely without overwriting
            bad_jsonc = Path(tmp) / "broken.jsonc"
            bad_raw = "// broken comment\n{not valid\n"
            bad_jsonc.write_text(bad_raw, encoding="utf-8")
            self.assertFalse(app.sync_opencode_config({"sync": True, "config_path": bad_jsonc, "app": ""}, models, 8000))
            self.assertEqual(bad_jsonc.read_text(encoding="utf-8"), bad_raw)

    def test_save_setup_updates_existing_settings_and_opencode_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server_exe = root / "stock" / "llama-server.exe"
            prism_exe = root / "prism" / "llama-server.exe"
            server_exe.parent.mkdir()
            prism_exe.parent.mkdir()
            server_exe.write_text("", encoding="utf-8")
            prism_exe.write_text("", encoding="utf-8")

            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps({"llama_server_executable": "C:/old/llama-server.exe", "opencode_sync": False}),
                encoding="utf-8",
            )
            oc_cfg = root / "opencode.json"
            oc_cfg.write_text("{}", encoding="utf-8")

            with mock.patch.object(first_run, "CONFIG_PATH", root / "config.json"), mock.patch.object(
                first_run, "MODELS_PATH", root / "models.json"
            ), mock.patch.object(first_run, "SETTINGS_PATH", settings_path):
                first_run.save_setup(
                    str(server_exe),
                    prismml_location=str(prism_exe),
                    opencode_sync=True,
                    opencode_config_path=str(oc_cfg),
                )

            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            updated_settings = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertIn("prismml", cfg["server"]["builds"])
            self.assertTrue(cfg["opencode"]["sync"])
            self.assertEqual(Path(updated_settings["llama_server_executable"]), server_exe.resolve())
            self.assertTrue(updated_settings["opencode_sync"])
            self.assertEqual(updated_settings["opencode_config_path"], str(oc_cfg))

    def test_tray_menu_prepares_models_active_actions_and_services(self) -> None:
        launched = []
        restarted = []
        copied = []
        service_calls = []
        tray = app.WindowsTrayIcon(
            "http://127.0.0.1:8766/",
            Path("unused.ico"),
            on_stop=lambda: None,
            on_quit=lambda: None,
            on_launch=launched.append,
            on_restart=lambda: restarted.append(True),
            on_copy_text=copied.append,
            on_service_action=lambda sid, act: service_calls.append((sid, act)),
        )
        prepared = tray._prepare_menu_data({
            "running": True,
            "running_profile_id": "q4-think",
            "running_name": "Qwen 4 — Thinking",
            "running_alias": "qwen-4-35b",
            "running_port": 8000,
            "external": False,
            "can_stop": True,
            "models": [{"id": "q4", "name": "Qwen 4", "profiles": [{"id": "q4-think", "name": "Thinking"}]}],
            "services": [
                {
                    "id": "openwebui",
                    "name": "OpenWebUI",
                    "live": True,
                    "open_url": "http://127.0.0.1:8181",
                    "controllable": True,
                    "can_start": False,
                    "can_stop": True,
                    "can_restart": True,
                }
            ],
        })
        self.assertTrue(prepared["running"])
        self.assertEqual(prepared["service_groups"][0]["id"], "openwebui")
        self.assertTrue(tray._handle_command(app.WindowsTrayIcon.CMD_RESTART))
        self.assertTrue(tray._handle_command(app.WindowsTrayIcon.CMD_COPY_API_URL))
        self.assertTrue(tray._handle_command(app.WindowsTrayIcon.CMD_COPY_ALIAS))
        launch_cmd = prepared["model_groups"][0]["profiles"][0]["cmd_id"]
        self.assertTrue(tray._handle_command(launch_cmd))
        stop_svc_cmd = next(a["cmd_id"] for a in prepared["service_groups"][0]["actions"] if a["label"] == "Stop")
        self.assertTrue(tray._handle_command(stop_svc_cmd))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not (restarted and copied == ["http://127.0.0.1:8000/v1", "qwen-4-35b"] and launched and service_calls):
            time.sleep(0.02)
        self.assertEqual(restarted, [True])
        self.assertEqual(copied, ["http://127.0.0.1:8000/v1", "qwen-4-35b"])
        self.assertEqual(launched, ["q4-think"])
        self.assertEqual(service_calls, [("openwebui", "stop")])

    def test_tray_handlers_emit_notifications_on_errors_and_launch(self) -> None:
        events = []

        def record(title: str, message: str, error: bool = False) -> None:
            events.append((title, message, error))

        with tempfile.TemporaryDirectory() as tmp:
            fake_oc = Path(tmp) / "OpenCode.exe"
            fake_oc.write_text("", encoding="utf-8")
            manager = mock.MagicMock()
            manager.registry.resolve.return_value = ({"id": "q4", "context": 65536, "mtp_supported": True}, {"id": "q4-think"})
            manager.launch.return_value = {
                "current": {
                    "name": "Qwen 4 — Thinking",
                    "port": 8000,
                    "resolved_options": {"context": 65536, "mtp": False},
                }
            }
            manager.restart_current.return_value = {
                "current": {
                    "name": "Qwen 4 — Thinking",
                    "port": 8000,
                    "resolved_options": {"context": 65536, "mtp": True},
                }
            }
            server = mock.MagicMock(service_lock=threading.Lock())
            config = {"_opencode": {"app": str(fake_oc)}, "services": {}}

            opened = []
            handlers = app.build_tray_handlers(
                manager,
                config,
                server,
                notify=record,
                copy_text=lambda text: text == "ok",
                open_path=opened.append,
            )

            handlers["launch"]("q4-think")
            handlers["restart"]()
            handlers["copy"]("ok")
            handlers["copy"]("fail")
            handlers["open_opencode"]()
            self.assertEqual(opened, [str(fake_oc)])

            manager.launch.side_effect = FileNotFoundError("missing model.gguf")
            manager.restart_current.side_effect = RuntimeError("external server running")
            manager.stop.side_effect = [RuntimeError("No model is running"), RuntimeError("access denied")]

            handlers["launch"]("q4-think")
            handlers["restart"]()
            handlers["stop"]()  # No model running -> silent idle return
            handlers["stop"]()  # Unexpected error -> error notification
            with mock.patch.object(app, "control_service", side_effect=ValueError("OpenWebUI is not configured")):
                handlers["service"]("openwebui", "start")
            failing_handlers = app.build_tray_handlers(
                manager,
                config,
                server,
                notify=record,
                copy_text=lambda _text: True,
                open_path=mock.Mock(side_effect=OSError("cannot launch app")),
            )
            failing_handlers["open_opencode"]()

        self.assertEqual(
            events,
            [
                ("Model ready", "Qwen 4 — Thinking ready (port 8000 · 65536 ctx · MTP off)", False),
                ("Model restarted", "Qwen 4 — Thinking ready (port 8000 · 65536 ctx · MTP on)", False),
                ("Clipboard copy failed", "Could not copy text to the Windows clipboard.", True),
                ("Launch failed", "missing model.gguf (see web-launcher.log)", True),
                ("Restart failed", "external server running (see web-launcher.log)", True),
                ("Stop failed", "access denied (see web-launcher.log)", True),
                ("openwebui start failed", "OpenWebUI is not configured (see web-launcher.log)", True),
                ("OpenCode failed", "cannot launch app (see web-launcher.log)", True),
            ],
        )

    def test_tray_show_notification_balloon(self) -> None:
        import os

        tray = app.WindowsTrayIcon(
            "http://127.0.0.1:8766/",
            Path("unused.ico"),
            on_stop=lambda: None,
            on_quit=lambda: None,
        )
        self.assertFalse(tray.show_notification("Title", "Before icon ready"))
        if os.name == "nt":
            import ctypes

            tray.hwnd = 1234
            tray.notify_data = app.NOTIFYICONDATAW()
            captured = []

            def fake_notify(message_id, nid_ptr):
                nid = ctypes.cast(nid_ptr, ctypes.POINTER(app.NOTIFYICONDATAW)).contents
                captured.append((message_id, nid.uFlags, nid.dwInfoFlags, nid.szInfoTitle, nid.szInfo))
                return 1

            with mock.patch.object(ctypes.windll.shell32, "Shell_NotifyIconW", side_effect=fake_notify):
                self.assertTrue(tray.show_notification("Launch failed", "Model file missing", error=True))
                self.assertTrue(tray.show_notification("Model ready", "Ready on port 8000", error=False))

            self.assertEqual(len(captured), 2)
            self.assertEqual(captured[0][0], app.WindowsTrayIcon.NIM_MODIFY)
            self.assertTrue(captured[0][1] & app.WindowsTrayIcon.NIF_INFO)
            self.assertEqual(captured[0][2], app.WindowsTrayIcon.NIIF_ERROR)
            self.assertEqual(captured[0][3], "Launch failed")
            self.assertEqual(captured[0][4], "Model file missing")
            self.assertEqual(captured[1][2], app.WindowsTrayIcon.NIIF_INFO)

    def test_tray_launch_options_and_apply_restart(self) -> None:
        model_mtp = {"id": "q4", "context": 65536, "mtp_supported": True}
        model_plain = {"id": "q36", "context": 64000, "mtp_supported": False}
        profile_64k = {"id": "p64", "context": 65536, "performance": {"cache_type_k": "f16", "cache_type_v": "f16"}}
        profile_128k = {"id": "p128", "context": 131072, "performance": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}}

        # Auto KV keeps defaults untouched when Context is Profile default, switches to q8_0 at 128K+, f16 below
        self.assertEqual(app.resolve_tray_launch_options(model_mtp, profile_64k, app.default_tray_launch_options()), {})
        self.assertEqual(
            app.resolve_tray_launch_options(model_mtp, profile_64k, {"context": 131072, "kv_cache": "auto", "mtp": True}),
            {"context": 131072, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "mtp": True},
        )
        self.assertEqual(
            app.resolve_tray_launch_options(model_plain, profile_128k, {"context": 65536, "kv_cache": "auto", "mtp": True}),
            {"context": 65536, "cache_type_k": "f16", "cache_type_v": "f16"},
        )
        self.assertEqual(
            app.resolve_tray_launch_options(model_plain, profile_64k, {"context": None, "kv_cache": "q8_f16", "mtp": None}),
            {"cache_type_k": "q8_0", "cache_type_v": "f16"},
        )
        self.assertEqual(
            app.resolve_tray_launch_options(model_plain, profile_64k, {"context": 131072, "kv_cache": "default", "mtp": None}),
            {"context": 131072},
        )

        # Flat status summary (real LaunchManager.status shape) formats context, KV, and MTP
        flat_summary = app.summarize_tray_launch({
            "status": "running",
            "name": "Qwen 4 — Thinking",
            "port": 8000,
            "resolved_options": {
                "context": 131072,
                "mtp": False,
                "performance": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            },
        })
        self.assertEqual(flat_summary, "Qwen 4 — Thinking ready (port 8000 · 131072 ctx · q8_0 KV · MTP off)")

        # Tray menu option state transitions & apply callback
        applied = []
        tray = app.WindowsTrayIcon(
            "http://127.0.0.1:8766/",
            Path("unused.ico"),
            on_stop=lambda: None,
            on_quit=lambda: None,
            on_apply_options=lambda: applied.append(tray.get_launch_options()),
        )
        prep = tray._prepare_menu_data({"running": True, "external": False, "can_stop": True})
        self.assertFalse(prep["has_overrides"])
        cmd_128k = next(item["cmd_id"] for item in prep["context_items"] if item["value"] == 131072)
        cmd_q8_f16 = next(item["cmd_id"] for item in prep["kv_items"] if item["value"] == "q8_f16")
        cmd_mtp_off = next(item["cmd_id"] for item in prep["mtp_items"] if item["value"] is False)
        self.assertTrue(tray._handle_command(cmd_128k))
        self.assertTrue(tray._handle_command(cmd_q8_f16))
        self.assertTrue(tray._handle_command(cmd_mtp_off))
        self.assertEqual(tray.get_launch_options(), {"context": 131072, "kv_cache": "q8_f16", "mtp": False})
        prep2 = tray._prepare_menu_data({"running": True, "external": False, "can_stop": True})
        self.assertTrue(prep2["has_overrides"])
        self.assertIn("128K", prep2["options_label"])
        self.assertTrue(tray._handle_command(app.WindowsTrayIcon.CMD_APPLY_OPTIONS))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not applied:
            time.sleep(0.02)
        self.assertEqual(applied, [{"context": 131072, "kv_cache": "q8_f16", "mtp": False}])
        self.assertTrue(tray._handle_command(prep2["reset_cmd"]))
        self.assertEqual(tray.get_launch_options(), app.default_tray_launch_options())

        # Handler integration passes resolved tray options to launch and restart_current(options_override=...)
        events = []
        manager = mock.MagicMock()
        manager.registry.resolve.return_value = (model_mtp, profile_64k)
        manager.status.return_value = {"status": "running", "id": "p64", "external": False}
        manager.launch.return_value = {
            "status": "running",
            "name": "Qwen 4 — Thinking",
            "port": 8000,
            "resolved_options": {
                "context": 131072,
                "mtp": True,
                "performance": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            },
        }
        manager.restart_current.return_value = manager.launch.return_value
        handlers = app.build_tray_handlers(
            manager,
            {"services": {}},
            mock.MagicMock(service_lock=threading.Lock()),
            notify=lambda t, m, error=False: events.append((t, m, error)),
            get_launch_options=lambda: {"context": 131072, "kv_cache": "auto", "mtp": True},
        )
        handlers["launch"]("p64")
        handlers["apply_options"]()
        manager.launch.assert_called_once_with("p64", {"context": 131072, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "mtp": True})
        manager.restart_current.assert_called_once_with(options_override={"context": 131072, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "mtp": True})
        self.assertEqual(
            events,
            [
                ("Model ready", "Qwen 4 — Thinking ready (port 8000 · 131072 ctx · q8_0 KV · MTP on)", False),
                ("Model restarted", "Qwen 4 — Thinking ready (port 8000 · 131072 ctx · q8_0 KV · MTP on)", False),
            ],
        )


def _write_identity_gguf(path: Path, strings: dict[str, str]) -> None:
    def kv_str(key: str, val: str) -> bytes:
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb

    entries = [kv_str("general.architecture", "qwen3moe"), *(kv_str(key, value) for key, value in strings.items())]
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, 0, len(entries)))
        for entry in entries:
            handle.write(entry)


class TrayVisibilityAndPossibleMatchTests(unittest.TestCase):
    PERFORMANCE_128K = {
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "batch_size": 2048,
        "ubatch_size": 2048,
        "parallel": 1,
        "fit": "on",
        "fit_target": 1024,
        "flash_attention": "on",
        "gpu_layers": "auto",
    }

    def _registry(self, root: Path) -> tuple[app.ModelRegistry, Path]:
        model_file = root / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
        projector = root / "mmproj-Qwen3.6-35B-A3B-F16.gguf"
        model_file.write_bytes(b"GGUF")
        projector.write_bytes(b"GGUF")
        sampling = dict(app.DEFAULT_SAMPLING)
        card = {
            "id": "qwen36-card",
            "name": "Qwen 3.6 35B A3B",
            "family": "Qwen 3.6",
            "model_path": str(model_file),
            "mmproj_path": str(projector),
            "alias": "qwen36",
            "quant": "Q4_K_XL",
            "context": 65536,
            "mtp_supported": True,
            "preset_library_id": "qwen36-35b-a3b",
            "profiles": [
                {"id": "q36-think", "name": "Thinking", "mode": "Thinking", "vision": False, "reasoning": "on", "sampling": sampling},
                {
                    "id": "q36-think-128k",
                    "name": "Thinking (128K q8_0)",
                    "mode": "Thinking",
                    "vision": False,
                    "reasoning": "on",
                    "mtp": True,
                    "context": 131072,
                    "sampling": sampling,
                    "performance": dict(self.PERFORMANCE_128K),
                },
                {"id": "q36-image", "name": "Image", "mode": "Image", "vision": True, "reasoning": "auto", "sampling": sampling},
            ],
        }
        models_path = root / "models.json"
        models_path.write_text(json.dumps({"version": 1, "models": [card]}), encoding="utf-8")
        library = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
        return app.ModelRegistry(models_path, library), root

    @staticmethod
    def _payload(name: str, model_path: Path, **extra) -> dict:
        return {
            "name": name,
            "family": "Test",
            "model_path": str(model_path),
            "reasoning": "auto",
            "defaults": {"context": 32768, "temperature": 0.8},
            **extra,
        }

    def test_tray_toggle_hides_a_model_from_the_launch_menu_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry, _root = self._registry(Path(tmp))
            self.assertEqual([item["id"] for item in registry.launch_menu()], ["qwen36-card"])
            self.assertEqual(registry.update_model_tray("qwen36-card", False)["tray_visible"], False)
            self.assertEqual(registry.launch_menu(), [])
            self.assertTrue(all(not item["tray_visible"] for item in registry.catalog()))
            self.assertTrue(json.loads(registry.path.read_text(encoding="utf-8"))["models"][0]["tray_hidden"])
            registry.update_model_tray("qwen36-card", True)
            self.assertEqual(len(registry.launch_menu()), 1)
            self.assertNotIn("tray_hidden", json.loads(registry.path.read_text(encoding="utf-8"))["models"][0])
            with self.assertRaises(ValueError):
                registry.update_model_tray("qwen36-card", "no")
            with self.assertRaises(KeyError):
                registry.update_model_tray("missing", True)

    def test_possible_matches_need_a_shared_name_and_a_corroborating_version_or_size(self) -> None:
        library = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
        newer_ornith = "C:/models/Ornith-1.7-9B-Q4_K_M.gguf"
        self.assertIsNone(library.match(newer_ornith))
        possible = library.possible_matches(newer_ornith)
        self.assertEqual(possible[0]["id"], "ornith15-9b")
        self.assertEqual(possible[0]["kind"], "library")
        self.assertIn("same size 9B", possible[0]["reasons"])
        self.assertEqual(library.possible_matches("C:/models/some-random-model-7b.gguf"), [])
        self.assertEqual(library.possible_matches("C:/models/Qwen-Q4_K_M.gguf"), [])
        self.assertEqual(library.possible_matches("C:/models/Qwen3.7-35B-A3B-Q4_K_M.gguf")[0]["id"], "qwen36-35b-a3b")

    def test_gguf_metadata_names_feed_possible_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            renamed = Path(tmp) / "my-favourite-finetune.gguf"
            _write_identity_gguf(renamed, {
                "general.basename": "Ornith-1.7",
                "general.size_label": "9B",
                "general.base_model.0.name": "Ornith 1.0 9B",
            })
            names = app.gguf_identity_names(str(renamed))
            self.assertEqual(names, ["Ornith-1.7 9B", "Ornith 1.0 9B"])
            library = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
            possible = library.possible_matches(str(renamed), names)
            self.assertEqual(possible[0]["id"], "ornith10")
            self.assertTrue(any(reason.startswith("from GGUF metadata") for reason in possible[0]["reasons"]))
        self.assertEqual(app.gguf_identity_names("C:/does/not/exist.gguf"), [])

    def test_confirmed_possible_match_bypasses_only_the_filename_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry, root = self._registry(Path(tmp))
            newer = root / "Ornith-1.7-9B-Q4_K_M.gguf"
            newer.write_bytes(b"GGUF")
            with self.assertRaisesRegex(ValueError, "does not match"):
                registry.add_model(self._payload("Ornith 1.7", newer, preset_id="ornith10"))
            registry.add_model(self._payload("Ornith 1.7", newer, preset_id="ornith10", preset_confirmed=True))
            model = next(item for item in registry.data["models"] if item["name"] == "Ornith 1.7")
            self.assertEqual(model["preset_library_id"], "ornith10")
            self.assertGreaterEqual(len(model["profiles"]), 2)
            with self.assertRaisesRegex(ValueError, "no longer exists"):
                registry.add_model(self._payload("Ornith x", newer, preset_id="missing-entry", preset_confirmed=True))

    def test_copying_a_similar_card_keeps_performance_and_drops_unusable_vision_and_mtp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry, root = self._registry(Path(tmp))
            newer = root / "Qwen3.7-35B-A3B-Q4_K_M.gguf"
            newer.write_bytes(b"GGUF")
            cards = registry.similar_cards(str(newer))
            self.assertEqual(cards[0]["id"], "qwen36-card")
            self.assertEqual(cards[0]["profiles"][1]["performance"]["cache_type_k"], "q8_0")
            with self.assertRaisesRegex(ValueError, "not both"):
                registry.add_model(self._payload("Qwen 3.7", newer, copy_profiles_from="qwen36-card", preset_id="qwen36-35b-a3b"))
            registry.add_model(self._payload("Qwen 3.7", newer, copy_profiles_from="qwen36-card"))
            model = next(item for item in registry.data["models"] if item["name"] == "Qwen 3.7")
            self.assertEqual(model["profiles_copied_from"], "qwen36-card")
            self.assertEqual(model["context"], 65536)
            self.assertEqual(model["preset_library_id"], "qwen36-35b-a3b")
            self.assertEqual([profile["name"] for profile in model["profiles"]], ["Thinking", "Thinking (128K q8_0)"])
            long_profile = model["profiles"][1]
            self.assertEqual(long_profile["context"], 131072)
            self.assertEqual(long_profile["performance"], self.PERFORMANCE_128K)
            self.assertNotIn("mtp", long_profile)
            self.assertTrue(all(profile["id"].startswith("user-") for profile in model["profiles"]))
            with self.assertRaisesRegex(ValueError, "no longer exists"):
                registry.add_model(self._payload("Qwen x", newer, copy_profiles_from="missing-card"))
            same_file = registry.similar_cards(registry.data["models"][0]["model_path"])
            self.assertTrue(same_file[0]["reasons"][0].startswith("this exact file"))


if __name__ == "__main__":
    unittest.main()
