from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error
import zipfile

import app
import setup as first_run
import updater as github_updater
import wizard as setup_wizard


class _FakeResponse:
    def __init__(self, data: bytes, headers: dict | None = None) -> None:
        self._buf = io.BytesIO(data)
        self.headers = headers or {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class SingleSourceRecommendationTests(unittest.TestCase):
    def test_app_and_setup_share_one_recommendation_source_for_8gb_32gb(self) -> None:
        app_rec = app.recommend_quants_for_system(8192, 32768, params_b=35.0, active_params_b=3.0, context_tokens=65536)
        with mock.patch.object(first_run, "detect_system_memory_mib", return_value=32768), mock.patch.object(
            first_run, "detect_nvidia_vram_mib", return_value=(8192, ["Example RTX 8GB (8.0 GiB)"])
        ):
            setup_rec = first_run.quant_recommendation_report()

        self.assertEqual(app_rec["tier"], setup_rec["tier"])
        self.assertEqual(app_rec["starter_picks"], setup_rec["starter_picks"])
        self.assertEqual(app_rec["primary_pick"]["id"], "qwen4-35b-a3b-gsq-rco")
        self.assertEqual(app_rec["primary_pick"]["quant"], "IQ3_XXS (GSQ-RCO)")
        self.assertEqual(app_rec["primary_pick"]["recommended_engine"], "strata")
        self.assertEqual(app_rec["primary_pick"]["evidence"], "measured")
        self.assertIn("100.8", app_rec["primary_pick"]["expected_speed"])
        self.assertGreaterEqual(app_rec["primary_pick"]["disk_gb_strata"], 70)

    def test_all_hardware_tiers_label_measured_vs_estimated_and_warn_on_low_disk(self) -> None:
        tiers = [
            (24576, 65536, True),
            (16384, 32768, True),
            (12288, 16384, True),
            (8192, 32768, True),
            (8192, 32768, False),
            (8192, 16384, True),
            (6144, 16384, True),
            (0, 32768, False),
            (0, 16384, False),
        ]
        for vram, ram, nvidia in tiers:
            rec = setup_wizard.recommend_hardware_picks(vram, ram, has_nvidia=nvidia, disk_free_gib=10.0)
            self.assertIn(rec["primary_pick"]["evidence"], {"measured", "estimated"})
            self.assertTrue(rec["primary_pick"]["expected_speed"])
            for pick in rec["starter_picks"]:
                self.assertIn(pick["evidence"], {"measured", "estimated"})
                self.assertTrue(pick["expected_speed"])
            if not nvidia:
                self.assertEqual(rec["primary_pick"]["recommended_engine"], "llama.cpp")
            if rec["primary_pick"]["disk_gb"] > 10.0:
                self.assertIsNotNone(rec["disk_warning"])

    def test_sourcing_guide_includes_strata_with_verified_github_link(self) -> None:
        guide = app.sourcing_guide_payload()
        urls = [item["url"] for item in guide["runtimes"]]
        self.assertIn("https://github.com/Niko1221/Strata", urls)


class WizardDiscoveryAndCardCreationTests(unittest.TestCase):
    def _make_qwen4_tree(self, root: Path) -> dict[str, Path]:
        control = root / "Strata" / "control"
        (control / "python").mkdir(parents=True)
        (control / "python" / "python.exe").write_bytes(b"")
        (control / "serve").mkdir(parents=True)
        (control / "bin").mkdir(parents=True)
        (control / "bin" / "strata.cmd").write_text("@echo off\n", encoding="utf-8")

        model_dir = root / "Models" / "ISTA-DASLab"
        (model_dir / "ngram").mkdir(parents=True)
        shard1 = model_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
        ple = model_dir / "ngram" / "Qwen4-35B-A3B-ngram-BF16.gguf"
        mmproj = model_dir / "mmproj-Qwen4-35B-A3B-BF16.gguf"
        for f in (shard1, ple, mmproj):
            f.write_bytes(b"GGUF")

        prep = root / "StrataData" / "Models" / "qwen4-35b-a3b" / "prepared" / "GSQ-RCO-IQ3_XXS"
        mtp = prep / "mtp-rt-blk40"
        mtp.mkdir(parents=True)
        trunk = prep / "trunk40-GSQ-RCO-IQ3_XXS.gguf"
        expert = prep / "expert-profile-40x256.bin"
        trunk.write_bytes(b"GGUF")
        expert.write_bytes(b"")
        (mtp / "experts.bin").write_bytes(b"")

        pack = root / "StrataData" / "packs" / "qwen4-35b-a3b-gsq-rco-iq3_xxs"
        (pack / "tokenizer").mkdir(parents=True)
        (pack / "native_experts.txt").write_text("", encoding="utf-8")
        (pack / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")

        install_dir = root / "StrataInstall"
        install_dir.mkdir()
        (install_dir / "strata-qwen4-35b-a3b-gsq-rco-iq3_xxs.json").write_text(json.dumps({
            "cwd": str(control),
            "model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
            "shape_title": "Qwen Qwen4-35B-A3B",
            "args": [
                "--pack", str(pack),
                "--native", str(trunk),
                "--ple-gguf", str(ple),
                "--expert-profile", str(expert),
            ],
            "qwen4_mtp": str(mtp),
            "qwen4_mtp_spec": 3,
            "vision": {"mmproj": str(mmproj)},
            "own_gguf_files": {"shard1": str(shard1), "mmproj": str(mmproj)},
        }), encoding="utf-8")

        return {
            "control": control,
            "model_dir": model_dir,
            "shard1": shard1,
            "ple": ple,
            "mmproj": mmproj,
            "strata_data": root / "StrataData",
            "install_dir": install_dir,
            "trunk": trunk,
            "pack": pack,
            "mtp": mtp,
            "expert": expert,
        }

    def test_discover_and_import_existing_strata_and_folder_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = self._make_qwen4_tree(Path(tmp))
            # Detect Strata via install config cwd
            detected = setup_wizard.detect_strata_install(install_dir=tree["install_dir"])
            self.assertTrue(detected["available"])
            self.assertEqual(Path(detected["control_dir"]), tree["control"].resolve())

            # Discover prepared Strata models for one-click import
            strata_models = setup_wizard.discover_strata_installed_models(install_dir=tree["install_dir"])
            self.assertEqual(len(strata_models), 1)
            sm = strata_models[0]
            self.assertTrue(sm["ready"])
            self.assertTrue(sm["is_qwen4"])
            self.assertEqual(Path(sm["model_path"]), tree["shard1"].resolve())
            self.assertEqual(Path(sm["ple_path"]), tree["ple"].resolve())
            self.assertEqual(Path(sm["mmproj_path"]), tree["mmproj"].resolve())
            self.assertEqual(Path(sm["strata"]["trunk_path"]), tree["trunk"].resolve())
            self.assertEqual(Path(sm["strata"]["pack_path"]), tree["pack"].resolve())

            # Discover via folder scan
            disc = setup_wizard.discover_model_files(tree["model_dir"], strata_data_dir=tree["strata_data"])
            self.assertEqual(Path(disc["model_path"]), tree["shard1"].resolve())
            self.assertEqual(Path(disc["ple_path"]), tree["ple"].resolve())
            self.assertEqual(Path(disc["mmproj_path"]), tree["mmproj"].resolve())
            self.assertTrue(disc["strata"]["ready"])

            folder_list = setup_wizard.scan_folder_for_models(Path(tmp) / "Models")
            self.assertEqual(len(folder_list), 1)
            self.assertEqual(folder_list[0]["name"], "Qwen 4 35B A3B GSQ-RCO")

    def test_wizard_creates_working_strata_and_llama_qwen4_cards_and_preserves_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = self._make_qwen4_tree(root)
            models_path = root / "models.json"
            models_path.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
            lib = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
            registry = app.ModelRegistry(models_path, lib)

            # 1. Create Qwen 4 Strata card (with fallback llama.cpp profiles + vision)
            strata_payload = setup_wizard.build_wizard_card_payload(
                model_path=str(tree["shard1"]),
                engine="strata",
                ple_path=str(tree["ple"]),
                mmproj_path=str(tree["mmproj"]),
                strata={
                    "trunk_path": str(tree["trunk"]),
                    "pack_path": str(tree["pack"]),
                    "expert_profile": str(tree["expert"]),
                    "mtp_path": str(tree["mtp"]),
                    "model_name": "qwen4-35b-a3b-gsq-rco-iq3_xxs",
                },
                selected_profiles=["strata_instruct_128k", "strata_thinking_128k", "strata_vision_64k", "llama_fallback"],
            )
            created_strata = registry.add_model(strata_payload)
            self.assertEqual(created_strata["engine"], "strata")
            self.assertEqual(created_strata["model_engine"], "strata")
            self.assertTrue(created_strata["mtp"])
            self.assertEqual(created_strata["recommended"]["context"], 131072)

            # 2. Create a second Qwen 4 card on llama.cpp only — first card must survive & backup must be created
            llama_payload = setup_wizard.build_wizard_card_payload(
                model_path=str(tree["shard1"]),
                engine="llama.cpp",
                name="Qwen 4 llama.cpp",
                ple_path=str(tree["ple"]),
                selected_profiles=["llama_everyday_64k", "llama_long_128k"],
            )
            created_llama = registry.add_model(llama_payload)
            self.assertEqual(created_llama["engine"], "llama.cpp")
            self.assertEqual(len(registry.data["models"]), 2)
            backups = list((root / "registry-backups").glob("models-*.json"))
            self.assertGreaterEqual(len(backups), 2)

            # 3. Verify LaunchManager.build_command builds valid commands for both engines
            exe = root / "llama-server.exe"
            exe.write_bytes(b"")
            cfg = first_run.build_config(exe, strata_control_dir=tree["control"])
            cfg["_server_builds"] = app.load_server_builds(cfg["server"]["builds"])
            manager = app.LaunchManager.__new__(app.LaunchManager)
            manager.config = cfg
            manager.registry = registry

            strata_cmd, strata_res, strata_details = manager.build_command(created_strata["id"])
            self.assertEqual(strata_details["engine"], "strata")
            self.assertIn("--engine", strata_cmd)
            self.assertEqual(strata_details["strata_config"]["thinking"], "off")
            self.assertTrue(strata_res["mtp"])

            llama_cmd, _, llama_details = manager.build_command(created_llama["id"])
            self.assertEqual(llama_details.get("engine", "llama.cpp"), "llama.cpp")
            self.assertIn("--ple", llama_cmd)
            self.assertIn("2048", llama_cmd)

    def test_rerun_setup_preserves_existing_models_builds_strata_goose_and_swampnet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server_dir = root / "llama"
            server_dir.mkdir()
            (server_dir / "llama-server.exe").write_bytes(b"")
            control = root / "Strata" / "control"
            (control / "python").mkdir(parents=True)
            (control / "python" / "python.exe").write_bytes(b"")
            (control / "serve").mkdir(parents=True)

            config_path = root / "config.json"
            models_path = root / "models.json"
            existing_models = {"version": 1, "models": [{"id": "keep-me", "name": "Keep Me"}]}
            models_path.write_text(json.dumps(existing_models), encoding="utf-8")
            config_path.write_text(json.dumps({
                "strata": {"control_dir": str(control), "outside_port": 8099},
                "goose": {"sync": True, "config_dir": str(root / "goose"), "app": ""},
                "swampnet": {"app": str(root / "Swampnet.bat")},
                "server": {"builds": {"nvidia": {"label": "Dory", "executable": str(root / "dory.exe"), "only_files": "dory"}}},
            }), encoding="utf-8")

            with mock.patch.object(first_run, "CONFIG_PATH", config_path), mock.patch.object(
                first_run, "MODELS_PATH", models_path
            ), mock.patch.object(first_run, "SETTINGS_PATH", root / "settings.json"):
                first_run.save_setup(str(server_dir))

            saved = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["strata"]["outside_port"], 8099)
            self.assertEqual(saved["goose"]["sync"], True)
            self.assertEqual(saved["swampnet"]["app"], str(root / "Swampnet.bat"))
            self.assertIn("nvidia", saved["server"]["builds"])
            self.assertEqual(json.loads(models_path.read_text(encoding="utf-8")), existing_models)

    def test_strata_validation_and_prepare_always_stops_server_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                setup_wizard.validate_strata_control_dir(root / "does-not-exist")

            tree = self._make_qwen4_tree(root)
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "--stop" in cmd:
                    return mock.Mock(returncode=0, stdout="", stderr="")
                return mock.Mock(returncode=1, stdout="", stderr="simulated download failure")

            with mock.patch.object(setup_wizard.subprocess, "run", side_effect=fake_run):
                with self.assertRaises(RuntimeError) as ctx:
                    setup_wizard.prepare_strata_model(tree["control"], data_dir=str(tree["strata_data"]))
            self.assertIn("simulated download failure", str(ctx.exception))
            self.assertTrue(any("--stop" in cmd for cmd in calls))


class GitHubUpdaterTests(unittest.TestCase):
    def test_version_comparison_and_sha_extraction(self) -> None:
        self.assertTrue(github_updater.is_newer("1.3.0", "1.2.0"))
        self.assertTrue(github_updater.is_newer("v2.0", "1.9.9"))
        self.assertFalse(github_updater.is_newer("1.2.0", "1.2.0"))
        self.assertFalse(github_updater.is_newer("1.1.9", "1.2.0"))
        digest = "a" * 64
        self.assertEqual(github_updater._extract_sha(f"SHA-256: `{digest}`"), digest)

    def test_check_release_and_safe_zip_update_preserves_local_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp)
            (app_dir / "app.py").write_text("# old app\n", encoding="utf-8")
            (app_dir / "config.json").write_text('{"keep": true}\n', encoding="utf-8")
            (app_dir / "models.json").write_text('{"version": 1, "models": [{"id": "mine"}]}\n', encoding="utf-8")
            (app_dir / "settings.json").write_text('{"openwebui_enabled": true}\n', encoding="utf-8")

            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w") as zf:
                zf.writestr("llama-launcher-v9.9.9/app.py", "# new app v9.9.9\n")
                zf.writestr("llama-launcher-v9.9.9/config.json", '{"should_not_overwrite": true}\n')
                zf.writestr("llama-launcher-v9.9.9/static/new.txt", "hello\n")
            zip_bytes = zip_buf.getvalue()
            zip_sha = hashlib.sha256(zip_bytes).hexdigest()

            release_payload = json.dumps({
                "tag_name": "v9.9.9",
                "html_url": "https://github.com/MilitantTurtle/llama-launcher/releases/tag/v9.9.9",
                "body": f"Release notes\nSHA-256: `{zip_sha}`",
                "assets": [{
                    "name": "llama-launcher-v9.9.9.zip",
                    "browser_download_url": "https://github.com/MilitantTurtle/llama-launcher/releases/download/v9.9.9/llama-launcher-v9.9.9.zip",
                    "size": len(zip_bytes),
                }],
            }).encode("utf-8")

            def fake_urlopen(req, timeout=15):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if "releases/latest" in url:
                    return _FakeResponse(release_payload)
                if url.endswith(".zip"):
                    return _FakeResponse(zip_bytes)
                raise AssertionError(f"Unexpected URL: {url}")

            up = github_updater.Updater(app_dir, urlopen_fn=fake_urlopen)
            checked = up.check(force=True)
            self.assertEqual(checked["state"], "available")
            self.assertEqual(checked["latest"], "9.9.9")
            self.assertEqual(checked["sha256"], zip_sha)

            applied = up.apply_update()
            self.assertEqual(applied["state"], "updated")
            self.assertTrue(applied["restart_required"])
            self.assertEqual((app_dir / "app.py").read_text(encoding="utf-8"), "# new app v9.9.9\n")
            self.assertEqual((app_dir / "static" / "new.txt").read_text(encoding="utf-8"), "hello\n")
            # Local config & models must be strictly untouched!
            self.assertEqual(json.loads((app_dir / "config.json").read_text(encoding="utf-8")), {"keep": True})
            self.assertEqual(json.loads((app_dir / "models.json").read_text(encoding="utf-8"))["models"][0]["id"], "mine")
            self.assertTrue(list((app_dir / "update-backups").glob("*/app.py")))

    def test_check_falls_back_to_main_commit_when_no_releases_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            commit_payload = json.dumps({
                "sha": "abcdef1234567890abcdef1234567890abcdef12",
                "html_url": "https://github.com/MilitantTurtle/llama-launcher/commit/abcdef1",
                "commit": {"message": "Add Easy Setup Wizard"},
            }).encode("utf-8")

            def fake_urlopen(req, timeout=15):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if "releases/latest" in url:
                    raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
                if "commits/main" in url:
                    return _FakeResponse(commit_payload)
                raise AssertionError(f"Unexpected URL: {url}")

            with mock.patch.object(github_updater, "_local_git_commit", return_value="1111111111111111111111111111111111111111"):
                up = github_updater.Updater(Path(tmp), urlopen_fn=fake_urlopen)
                res = up.check(force=True)
            self.assertEqual(res["state"], "available")
            self.assertEqual(res["source"], "main")
            self.assertEqual(res["latest"], "abcdef1")

    def test_muse_glimmer_1_5_preset_matches_and_applies_creator_settings(self) -> None:
        lib = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
        for sample in (
            r"C:\models\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            r"C:\models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf",
            r"C:\models\Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf",
            r"C:\models\Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        ):
            matched = lib.match(sample)
            self.assertIsNotNone(matched, sample)
            self.assertEqual(matched["id"], "muse-glimmer-1-5-30b")
        self.assertIsNone(lib.match(r"C:\models\Muse-Glimmer-1.0-30B-Q4_K.gguf"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
            gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)
            models_path = root / "models.json"
            models_path.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
            registry = app.ModelRegistry(models_path, lib)
            created = registry.add_model({
                "name": "Meta Muse Glimmer 1.5 30B",
                "family": "Muse Glimmer",
                "model_path": str(gguf),
                "preset_id": "muse-glimmer-1-5-30b",
            })
            self.assertEqual(created["recommended"]["temperature"], 1.0)
            self.assertEqual(created["recommended"]["top_p"], 0.95)
            self.assertEqual(created["recommended"]["top_k"], 64)
            profiles = registry.data["models"][0]["profiles"]
            self.assertEqual([p["name"] for p in profiles], ["Medium Effort", "High Effort", "Extra High Effort", "Low Effort"])
            self.assertIn("--chat-template-kwargs", profiles[0]["extra_args"])
            self.assertIn("medium", profiles[0]["extra_args"][1])

    def test_custom_services_validation_grouping_and_setup_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "Start-Custom.ps1"
            script.write_text("# test\n", encoding="utf-8")
            parsed = app.load_custom_services([
                {
                    "id": "router_local",
                    "name": "Router Local",
                    "group": "Router",
                    "row_label": "Local :8775",
                    "port": 8775,
                    "health_url": "http://127.0.0.1:8775/health",
                    "open_url": "http://127.0.0.1:8775/health",
                    "script": str(script),
                },
                {
                    "id": "router_mcp",
                    "name": "Router MCP",
                    "group": "Router",
                    "row_label": "MCP :8770",
                    "port": 8770,
                    "health_url": "http://127.0.0.1:8770/health",
                    "open_url": "http://127.0.0.1:8770/guide",
                    "script": str(script),
                },
            ])
            self.assertEqual(set(parsed.keys()), {"router_local", "router_mcp"})
            self.assertEqual(parsed["router_local"]["group"], "Router")
            self.assertTrue(parsed["router_local"]["custom"])
            with self.assertRaises(ValueError):
                app.load_custom_services([{"id": "openwebui", "name": "Dup", "health_url": "http://127.0.0.1:8181"}])

            # setup.py save_setup preserves custom_services on re-run
            server_dir = root / "llama"
            server_dir.mkdir()
            (server_dir / "llama-server.exe").write_bytes(b"")
            cfg_path = root / "config.json"
            models_path = root / "models.json"
            settings_path = root / "settings.json"
            cfg_path.write_text(json.dumps({
                "custom_services": [{"id": "router_local", "name": "Router", "health_url": "http://127.0.0.1:8775/health"}],
            }), encoding="utf-8")
            with (
                mock.patch.object(first_run, "CONFIG_PATH", cfg_path),
                mock.patch.object(first_run, "MODELS_PATH", models_path),
                mock.patch.object(first_run, "SETTINGS_PATH", settings_path),
            ):
                first_run.save_setup(server_dir / "llama-server.exe")
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["custom_services"][0]["id"], "router_local")

    def test_data_dir_resolution_and_updater_preserves_data_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "config.json").write_text('{"keep": "data"}', encoding="utf-8")
            with mock.patch.object(app, "APP_DIR", root), mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LAUNCHPAD_DATA_DIR", None)
                self.assertEqual(app._resolve_data_dir(), data_dir)
            self.assertIn("data", github_updater.PRESERVED_NAMES)

    def test_swampnet_api_contract_fields_present_in_catalog_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)
            models_path = root / "models.json"
            models_path.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
            lib = app.ModelCardPresetLibrary(app.APP_DIR / "preset-library.json")
            registry = app.ModelRegistry(models_path, lib)
            registry.add_model({
                "name": "Qwen 4",
                "family": "Qwen",
                "model_path": str(gguf),
                "preset_id": "qwen4-35b-a3b",
            })
            items = registry.catalog()
            self.assertTrue(items)
            # Exact fields Swampnet's app/launchpad.py reads from /api/catalog
            for key in ("id", "model_id", "name", "group", "family", "mode", "vision", "recommended", "generation", "engine", "model_engine"):
                self.assertIn(key, items[0])
            self.assertIn("context", items[0]["recommended"])
            self.assertIn("reasoning", items[0]["generation"])


if __name__ == "__main__":
    unittest.main()
