from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys


APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
SETTINGS_PATH = APP_DIR / "settings.json"
MODELS_PATH = APP_DIR / "models.json"
AUTOMATIC_DEVICE = "auto"
CPU_DEVICE = "none"

RECOMMENDED_LINKS = {
    "llama_cpp_releases": "https://github.com/ggml-org/llama.cpp/releases",
    "prismml_fork": "https://huggingface.co/prism-ml",
    "hf_trending_gguf": "https://huggingface.co/models?library=gguf&pipeline_tag=text-generation&sort=trending",
    "qwen4_gsq_rco": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
}


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    if not password:
        raise ValueError("Password cannot be empty")
    salt = salt or secrets.token_bytes(16)
    n, r, p = 16_384, 8, 1
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${salt.hex()}${digest.hex()}"


def resolve_llama_server(value: str | Path) -> Path:
    path = Path(str(value).strip().strip('"')).expanduser().resolve()
    if path.is_dir():
        path = path / "llama-server.exe"
    if path.name.casefold() != "llama-server.exe" or not path.is_file():
        raise FileNotFoundError("Choose the folder containing llama-server.exe")
    return path


def parse_device_list(output: str) -> list[tuple[str, str]]:
    devices: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in output.splitlines():
        match = re.match(r"^\s*([A-Za-z][A-Za-z0-9_.-]*\d+):\s*(\S.*)$", line)
        if not match or match.group(1).casefold() in seen:
            continue
        device_id, description = match.group(1), match.group(2).strip()
        seen.add(device_id.casefold())
        devices.append((device_id, description))
    return devices


def detect_devices(executable: Path, timeout: float = 15.0) -> list[tuple[str, str]]:
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            [str(executable), "--list-devices"],
            cwd=str(executable.parent),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            creationflags=creation_flags,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_device_list(f"{completed.stdout}\n{completed.stderr}")


def detect_system_memory_mib() -> int | None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = (
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("sullAvailExtendedVirtual", ctypes.c_uint64),
            )

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullTotalPhys / 1_048_576)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024)
    return None


def detect_nvidia_vram_mib() -> tuple[int | None, list[str]]:
    import shutil
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None, []
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
            creationflags=creation_flags,
        )
    except (OSError, subprocess.SubprocessError):
        return None, []
    total = 0
    names: list[str] = []
    for line in completed.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            mib = int(parts[1])
            total += mib
            names.append(f"{parts[0]} ({mib / 1024:.1f} GiB)")
    return (total if total > 0 else None), names


def quant_recommendation_report(executable: Path | None = None) -> dict:
    ram_mib = detect_system_memory_mib()
    vram_mib, gpu_names = detect_nvidia_vram_mib()
    devices = detect_devices(executable) if executable and executable.is_file() else []
    if vram_mib is None and devices:
        parsed_vram = 0
        for dev_id, desc in devices:
            m = re.search(r"\((\d+)\s*MiB", desc, re.IGNORECASE)
            if m:
                mib = int(m.group(1))
                parsed_vram += mib
                gpu_names.append(f"{dev_id}: {desc.split('(')[0].strip()} ({mib / 1024:.1f} GiB)")
        if parsed_vram > 0:
            vram_mib = parsed_vram

    vram_gib = (vram_mib or 0) / 1024.0
    ram_gib = (ram_mib or 0) / 1024.0
    if vram_gib >= 20:
        tier = "High VRAM (20+ GiB)"
        picks = [
            "Dense 27B at Q4_K_M / IQ4_XS (full GPU)",
            "MoE 35B-A3B at UD-Q4_K_XL / Q4_K_M with 64K+ context",
        ]
    elif vram_gib >= 11:
        tier = "Mid-High VRAM (11-19 GiB)"
        picks = [
            "Dense 9B-14B at Q6_K or Q4_K_M (full GPU)",
            "MoE 35B-A3B at UD-Q4_K_XL or IQ3_XXS (MoE offload with batch/ubatch 2048)",
        ]
    elif vram_gib >= 6.5:
        tier = "8 GB VRAM class" + (" + 24+ GB RAM" if ram_gib >= 24 else "")
        picks = [
            "Full GPU (fastest): Dense 4B-9B at Q4_K_M / UD-Q4_K_XL",
            (
                "MoE RAM offload + SSD --ple: Qwen 4 35B-A3B GSQ-RCO (IQ3_XXS + ngram shard, batch/ubatch 2048)"
                if ram_gib >= 24
                else "Compact 12B tight fit: Gemma 4 12B QAT at Q4_0"
            ),
            "Experimental 27B full-GPU: Ternary Bonsai 2.5 27B PTQ1_0 (requires PrismML fork)",
        ]
    elif vram_gib >= 3.5:
        tier = "Entry GPU (4-6 GiB VRAM)"
        picks = [
            "Dense 4B at Q4_K_M or IQ4_XS (full GPU)",
            "Dense 1B-2B at Q8_0 / Q6_K for ultra-low-latency tool calling",
        ]
    else:
        tier = "CPU / System RAM only"
        picks = [
            "Dense 1B-4B at Q4_K_M (--device none)",
            "MoE 35B-A3B at IQ3_XXS only if 32+ GiB RAM is free",
        ]
    return {
        "tier": tier,
        "vram_mib": vram_mib,
        "ram_mib": ram_mib,
        "gpus": gpu_names,
        "recommended_picks": picks,
        "links": RECOMMENDED_LINKS,
    }


def detect_opencode_defaults() -> tuple[str, str]:
    home = Path.home()
    config_candidate = ""
    for rel in (home / ".config" / "opencode" / "opencode.json", home / ".config" / "opencode" / "opencode.jsonc"):
        if rel.is_file():
            config_candidate = str(rel)
            break
    app_candidate = ""
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
        # OpenCode's installer has used both folders, and its December 2026 update renamed OpenCode.exe.
        for folder in (local_app / "Programs" / "OpenCode", local_app / "OpenCode"):
            for name in ("opencode-desktop.exe", "OpenCode.exe"):
                if not app_candidate and (folder / name).is_file():
                    app_candidate = str(folder / name)
    return config_candidate, app_candidate


def build_config(
    executable: Path,
    username: str = "",
    password: str = "",
    device: str = AUTOMATIC_DEVICE,
    *,
    prismml_executable: Path | None = None,
    opencode_sync: bool = False,
    opencode_config_path: str = "",
    opencode_app_path: str = "",
) -> dict:
    username = username.strip()
    device = device.strip() or AUTOMATIC_DEVICE
    if bool(username) != bool(password):
        raise ValueError("Enter both a username and password, or leave both blank")
    if ":" in username:
        raise ValueError("Username cannot contain a colon")
    authentication = {"enabled": False, "username": "", "password_hash": ""}
    if username:
        authentication = {
            "enabled": True,
            "username": username,
            "password_hash": hash_password(password),
        }
    builds = {}
    if prismml_executable is not None:
        builds["prismml"] = {
            "label": "PrismML (Ternary)",
            "executable": str(prismml_executable),
            "note": "Use only for PTQ1_0 / PQ2_0 ternary models",
        }
    opencode_cfg = {
        "sync": bool(opencode_sync),
        "config_path": opencode_config_path.strip(),
        "app": opencode_app_path.strip(),
    }
    return {
        "host": "0.0.0.0",
        "port": 8766,
        "allowed_networks": [
            "127.0.0.0/8",
            "10.0.0.0/8",
            "172.16.0.0/12",
            "192.168.0.0/16",
        ],
        "models_file": "models.json",
        "authentication": authentication,
        "opencode": opencode_cfg,
        "server": {
            "executable": str(executable),
            "builds": builds,
            "host": "0.0.0.0",
            "port": 8000,
            "device": device,
            "gpu_layers": 0 if device.casefold() == CPU_DEVICE else "auto",
            "fit": "on",
            "flash_attention": "on",
            "parallel": 1,
            "batch_size": 512,
            "ubatch_size": 256,
            "timeout": 7200,
            "extra_args": [],
        },
        "environment": {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        },
    }


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_setup(
    server_location: str,
    username: str = "",
    password: str = "",
    device: str = AUTOMATIC_DEVICE,
    *,
    prismml_location: str = "",
    opencode_sync: bool = False,
    opencode_config_path: str = "",
    opencode_app_path: str = "",
) -> Path:
    executable = resolve_llama_server(server_location)
    prismml_executable = resolve_llama_server(prismml_location) if prismml_location.strip() else None
    if opencode_sync and not opencode_config_path.strip():
        raise ValueError("Enter an OpenCode config path or disable OpenCode sync")
    config = build_config(
        executable,
        username,
        password,
        device,
        prismml_executable=prismml_executable,
        opencode_sync=opencode_sync,
        opencode_config_path=opencode_config_path,
        opencode_app_path=opencode_app_path,
    )
    # Settings the wizard does not ask about (Strata, Goose, Swampnet, other llama.cpp builds) survive running it again.
    if CONFIG_PATH.is_file():
        try:
            previous = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = None
        if isinstance(previous, dict):
            for key in ("strata", "goose", "swampnet"):
                if isinstance(previous.get(key), dict):
                    config[key] = previous[key]
            previous_server = previous.get("server")
            previous_builds = previous_server.get("builds") if isinstance(previous_server, dict) else None
            if isinstance(previous_builds, dict):
                for build_id, build in previous_builds.items():
                    if build_id != "prismml":  # the wizard has its own field for PrismML
                        config["server"]["builds"].setdefault(build_id, build)
    write_json_atomic(CONFIG_PATH, config)
    if not MODELS_PATH.exists():
        write_json_atomic(MODELS_PATH, {"version": 1, "models": []})
    if SETTINGS_PATH.is_file():
        try:
            existing_settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_settings = None
        if isinstance(existing_settings, dict):
            existing_settings["llama_server_executable"] = str(executable)
            existing_settings["opencode_sync"] = bool(opencode_sync)
            existing_settings["opencode_config_path"] = opencode_config_path.strip()
            existing_settings["opencode_app_path"] = opencode_app_path.strip()
            write_json_atomic(SETTINGS_PATH, existing_settings)
    return executable


def graphical_setup() -> bool:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        return False
    import webbrowser

    root = tk.Tk()
    root.title("Local Model Launchpad - Setup Wizard")
    root.resizable(False, False)

    folder = tk.StringVar()
    prismml_folder = tk.StringVar()
    automatic_label = "Automatic (recommended)"
    cpu_label = "CPU only (--device none)"
    device_choice = tk.StringVar(value=automatic_label)
    device_values = {automatic_label: AUTOMATIC_DEVICE, cpu_label: CPU_DEVICE}

    detected_oc_cfg, detected_oc_app = detect_opencode_defaults()
    opencode_sync = tk.BooleanVar(value=False)
    opencode_cfg = tk.StringVar(value=detected_oc_cfg)
    opencode_app = tk.StringVar(value=detected_oc_app)

    username = tk.StringVar()
    password = tk.StringVar()
    status = tk.StringVar(value="Step 1: Point Launchpad at your llama.cpp folder (or download it from the link above).")
    completed = {"value": False}

    outer = ttk.Frame(root, padding=16)
    outer.grid(sticky="nsew")
    notebook = ttk.Notebook(outer)
    notebook.grid(row=0, column=0, columnspan=2, sticky="nsew")

    tab_runtime = ttk.Frame(notebook, padding=14)
    tab_advisor = ttk.Frame(notebook, padding=14)
    tab_integrations = ttk.Frame(notebook, padding=14)
    notebook.add(tab_runtime, text="1. Runtime & GPUs")
    notebook.add(tab_advisor, text="2. Quant & Model Guide")
    notebook.add(tab_integrations, text="3. OpenCode & Security")

    def open_url(url: str) -> None:
        webbrowser.open(url)

    # --- Tab 1: Runtime & Devices ---
    dl_bar = ttk.Frame(tab_runtime)
    dl_bar.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 10))
    dl_bar.columnconfigure(0, weight=1)
    ttk.Label(
        dl_bar,
        text="Need llama.cpp? Download win-cuda-12.4-x64 + cudart (NVIDIA) or win-vulkan-x64 (AMD/Intel):",
        wraplength=430,
        justify="left",
    ).grid(row=0, column=0, sticky="w")
    ttk.Button(
        dl_bar,
        text="Download llama.cpp",
        command=lambda: open_url(RECOMMENDED_LINKS["llama_cpp_releases"]),
    ).grid(row=0, column=1, sticky="e", padx=(8, 0))

    ttk.Label(tab_runtime, text="Default llama.cpp folder or llama-server.exe (use v1.1.1+ for Qwen 4 / MTP / --ple)").grid(row=1, column=0, columnspan=3, sticky="w")
    ttk.Entry(tab_runtime, textvariable=folder, width=60).grid(row=2, column=0, padx=(0, 8), pady=(4, 10), sticky="ew")

    def refresh_devices() -> None:
        try:
            executable = resolve_llama_server(folder.get())
        except (OSError, ValueError) as error:
            messagebox.showerror("Unable to inspect devices", str(error), parent=root)
            return
        status.set("Asking llama-server which compute devices are available...")
        root.update_idletasks()
        detected = detect_devices(executable)
        device_values.clear()
        device_values[automatic_label] = AUTOMATIC_DEVICE
        for device_id, description in detected:
            device_values[f"{device_id} - {description}"] = device_id
        device_values[cpu_label] = CPU_DEVICE
        device_box.configure(values=list(device_values))
        device_choice.set(automatic_label)
        refresh_hardware_view(executable)
        status.set(
            f"Detected {len(detected)} accelerator device{'s' if len(detected) != 1 else ''}. "
            "Automatic is the safest default."
            if detected
            else "No accelerator was reported. Automatic remains available; CPU-only is the explicit fallback."
        )

    def browse_runtime(target_var: tk.StringVar, title: str, *, inspect: bool = False) -> None:
        selected = filedialog.askdirectory(title=title)
        if selected:
            target_var.set(selected)
            if inspect:
                refresh_devices()

    ttk.Button(tab_runtime, text="Browse...", command=lambda: browse_runtime(folder, "Choose folder containing llama-server.exe", inspect=True)).grid(row=2, column=1, pady=(4, 10))
    ttk.Button(tab_runtime, text="Detect", command=refresh_devices).grid(row=2, column=2, pady=(4, 10), padx=(6, 0))

    ttk.Label(tab_runtime, text="Compute device").grid(row=3, column=0, columnspan=3, sticky="w")
    device_box = ttk.Combobox(tab_runtime, textvariable=device_choice, state="readonly", width=78)
    device_box.configure(values=list(device_values))
    device_box.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(4, 14))

    ttk.Separator(tab_runtime).grid(row=5, column=0, columnspan=3, sticky="ew", pady=(0, 10))
    prism_row = ttk.Frame(tab_runtime)
    prism_row.grid(row=6, column=0, columnspan=3, sticky="ew")
    ttk.Label(prism_row, text="Optional PrismML llama.cpp fork (for PTQ1_0 / PQ2_0 ternary models)").pack(side="left")
    ttk.Button(prism_row, text="Get PrismML fork", command=lambda: open_url(RECOMMENDED_LINKS["prismml_fork"])).pack(side="right")
    ttk.Entry(tab_runtime, textvariable=prismml_folder, width=60).grid(row=7, column=0, padx=(0, 8), pady=(4, 4), sticky="ew")
    ttk.Button(tab_runtime, text="Browse...", command=lambda: browse_runtime(prismml_folder, "Choose folder containing PrismML llama-server.exe")).grid(row=7, column=1, pady=(4, 4))

    # --- Tab 2: Hardware Advisor & Model Sourcing ---
    advisor_text = tk.StringVar()

    def refresh_hardware_view(executable: Path | None = None) -> None:
        if executable is None:
            try:
                executable = resolve_llama_server(folder.get()) if folder.get().strip() else None
            except (OSError, ValueError):
                executable = None
        report = quant_recommendation_report(executable)
        ram_str = f"{report['ram_mib'] / 1024:.1f} GiB" if report["ram_mib"] else "Not detected"
        vram_str = f"{report['vram_mib'] / 1024:.1f} GiB" if report["vram_mib"] else "None detected"
        gpus_str = ", ".join(report["gpus"]) if report["gpus"] else "None"
        lines = [
            f"Hardware class: {report['tier']}",
            f"GPU / VRAM: {vram_str} ({gpus_str})",
            f"System RAM: {ram_str}",
            "",
            "Recommended starting quants & models:",
            *[f"  • {pick}" for pick in report["recommended_picks"]],
            "",
            "Companion files when adding a model in Launchpad:",
            "  • Main GGUF: if split (-00001-of-0000N.gguf), keep all parts together and pick part 00001.",
            "  • Vision projector (mmproj-*.gguf): optional, only for image input.",
            "  • N-gram / PLE shard (--ple): required for Qwen 4 GSQ-RCO when using separate ngram/*.gguf on SSD.",
            "  • Open Launchpad after setup and click 'Setup & Quant Guide' for interactive sizing per model!",
        ]
        advisor_text.set("\n".join(lines))

    ttk.Label(tab_advisor, textvariable=advisor_text, justify="left", wraplength=590).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
    src_btns = ttk.Frame(tab_advisor)
    src_btns.grid(row=1, column=0, columnspan=2, sticky="w")
    ttk.Button(src_btns, text="Refresh Hardware Check", command=lambda: refresh_hardware_view()).pack(side="left", padx=(0, 8))
    ttk.Button(src_btns, text="Browse Trending GGUFs", command=lambda: open_url(RECOMMENDED_LINKS["hf_trending_gguf"])).pack(side="left", padx=(0, 8))
    ttk.Button(src_btns, text="Qwen 4 GSQ-RCO GGUFs", command=lambda: open_url(RECOMMENDED_LINKS["qwen4_gsq_rco"])).pack(side="left")
    refresh_hardware_view()

    # --- Tab 3: OpenCode & LAN Login ---
    ttk.Label(tab_integrations, text="Optional OpenCode coding-client integration (editable anytime in Settings)").grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(
        tab_integrations,
        text="Sync registered & active models to OpenCode's 'launchpad' provider",
        variable=opencode_sync,
    ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 8))
    ttk.Label(tab_integrations, text="OpenCode config file (opencode.json / opencode.jsonc)").grid(row=2, column=0, columnspan=2, sticky="w")
    ttk.Entry(tab_integrations, textvariable=opencode_cfg, width=58).grid(row=3, column=0, padx=(0, 8), pady=(4, 8), sticky="ew")
    ttk.Button(
        tab_integrations,
        text="Browse...",
        command=lambda: opencode_cfg.set(filedialog.askopenfilename(title="Choose opencode.json / opencode.jsonc", filetypes=[("OpenCode config", "*.json *.jsonc"), ("All files", "*.*")]) or opencode_cfg.get()),
    ).grid(row=3, column=1, pady=(4, 8))
    ttk.Label(tab_integrations, text="OpenCode Desktop executable for Windows tray shortcut (optional)").grid(row=4, column=0, columnspan=2, sticky="w")
    ttk.Entry(tab_integrations, textvariable=opencode_app, width=58).grid(row=5, column=0, padx=(0, 8), pady=(4, 12), sticky="ew")
    ttk.Button(
        tab_integrations,
        text="Browse...",
        command=lambda: opencode_app.set(filedialog.askopenfilename(title="Choose OpenCode.exe", filetypes=[("Executable", "*.exe"), ("All files", "*.*")]) or opencode_app.get()),
    ).grid(row=5, column=1, pady=(4, 12))

    ttk.Separator(tab_integrations).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(2, 10))
    ttk.Label(tab_integrations, text="Optional LAN login (leave both blank for no login)").grid(row=7, column=0, columnspan=2, sticky="w")
    ttk.Label(tab_integrations, text="Username").grid(row=8, column=0, sticky="w", pady=(6, 2))
    ttk.Entry(tab_integrations, textvariable=username, width=32).grid(row=9, column=0, sticky="w")
    ttk.Label(tab_integrations, text="Password").grid(row=10, column=0, sticky="w", pady=(6, 2))
    ttk.Entry(tab_integrations, textvariable=password, show="*", width=32).grid(row=11, column=0, sticky="w")

    ttk.Label(outer, textvariable=status, foreground="#555555", wraplength=520).grid(
        row=1, column=0, sticky="w", pady=(12, 4)
    )

    def save() -> None:
        try:
            selected_device = device_values.get(device_choice.get(), AUTOMATIC_DEVICE)
            executable = save_setup(
                folder.get(),
                username.get(),
                password.get(),
                selected_device,
                prismml_location=prismml_folder.get(),
                opencode_sync=opencode_sync.get(),
                opencode_config_path=opencode_cfg.get(),
                opencode_app_path=opencode_app.get(),
            )
        except (OSError, ValueError) as error:
            messagebox.showerror("Setup could not be saved", str(error), parent=root)
            return
        completed["value"] = True
        messagebox.showinfo(
            "Setup complete",
            f"Launchpad is configured to use:\n{executable}\n\nDevice: {selected_device}\n"
            "You can edit config.json or Settings in the Web UI at any time.",
            parent=root,
        )
        root.destroy()

    ttk.Button(outer, text="Save and continue", command=save).grid(row=1, column=1, sticky="e", pady=(12, 4))
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return completed["value"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Create Local Model Launchpad config.json")
    parser.add_argument("--llama-server", help="Folder containing llama-server.exe, or the executable itself")
    parser.add_argument("--prismml-server", default="", help="Optional PrismML llama-server.exe folder/path for ternary models")
    parser.add_argument("--username", default="", help="Optional HTTP Basic username")
    parser.add_argument("--password", default="", help="Optional HTTP Basic password")
    parser.add_argument("--device", default=AUTOMATIC_DEVICE, help="llama.cpp device id, 'auto', or 'none' for CPU")
    parser.add_argument("--opencode-sync", action="store_true", help="Enable syncing models to OpenCode")
    parser.add_argument("--opencode-config", default="", help="Optional path to opencode.json / opencode.jsonc")
    parser.add_argument("--opencode-app", default="", help="Optional path to OpenCode desktop executable")
    parser.add_argument("--recommend-quants", action="store_true", help="Print detected hardware, quant recommendations, and download links as JSON")
    parser.add_argument("--hash-password", metavar="PASSWORD", help="Print a config-compatible password hash and exit")
    args = parser.parse_args()
    if args.hash_password is not None:
        print(hash_password(args.hash_password))
        return 0
    if args.recommend_quants:
        exe = None
        if args.llama_server:
            try:
                exe = resolve_llama_server(args.llama_server)
            except (OSError, ValueError):
                exe = None
        print(json.dumps(quant_recommendation_report(exe), indent=2))
        return 0
    if args.llama_server:
        try:
            executable = save_setup(
                args.llama_server,
                args.username,
                args.password,
                args.device,
                prismml_location=args.prismml_server,
                opencode_sync=args.opencode_sync,
                opencode_config_path=args.opencode_config,
                opencode_app_path=args.opencode_app,
            )
        except (OSError, ValueError) as error:
            print(f"Setup failed: {error}", file=sys.stderr)
            return 1
        print(f"Configured llama-server: {executable}")
        return 0
    try:
        if graphical_setup():
            return 0
    except Exception as error:
        print(f"Graphical setup failed: {error}", file=sys.stderr)
    print("Setup was cancelled. Run setup.py again, or copy config.example.json to config.json and edit it.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
