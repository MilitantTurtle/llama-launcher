# Local Model Launchpad

[![Tests](https://github.com/MilitantTurtle/llama-launcher/actions/workflows/tests.yml/badge.svg)](https://github.com/MilitantTurtle/llama-launcher/actions/workflows/tests.yml)

A Windows-first web launchpad for running local GGUF models with `llama-server.exe`. It includes a source-linked model preset library, model/profile management, live status and logs, and a Windows tray menu.

Configuration, model paths, credentials, logs, and other runtime state stay local and are excluded from version control.

## Licence

Local Model Launchpad is available under the [PolyForm Noncommercial License 1.0.0](LICENSE) (`PolyForm-Noncommercial-1.0.0`). You may use it, fork it, change it, and redistribute it for non-commercial purposes. Commercial use is not permitted.

Because the licence restricts commercial use, this project is source-available rather than OSI-approved open-source software.

## Screenshots

### Running dashboard

Monitor memory use, connected local services, and the active llama-server process from one place.

![Launchpad dashboard with a local model running](docs/images/launchpad-running.jpg)

### Model profiles and launch controls

Choose a task-specific preset, then review or edit its sampling, context, reasoning, and performance settings before launch.

![Expanded Qwen model card showing coding preset and launch settings](docs/images/launchpad-presets.jpg)

## Quick start

Requirements:

- Windows 10 or 11
- Python 3.11 or newer on `PATH`
- A recent llama.cpp build containing `llama-server.exe`

Right-click `start-launchpad.ps1`, choose **Run with PowerShell**, and complete the 4-step first-run wizard:

1. **Runtime & GPUs:** Point Launchpad at the folder containing `llama-server.exe` (with direct download links for official `llama.cpp` releases, optional [Strata](https://github.com/Niko1221/Strata) (MIT licence), and the optional PrismML ternary fork) and inspect available compute devices.
2. **Recommended Model:** Review detected GPU VRAM, system RAM, free disk space, and the single top recommended model for your hardware class (with clear **Measured** vs **Estimated** speed notes).
3. **Add / Import Model (Optional):** One-click import any model already prepared by Strata, or point at an existing GGUF file/folder and tick ready-made profiles (Everyday, Thinking, Long context, Pictures) without editing JSON.
4. **OpenCode & Security:** Optionally enable automatic OpenCode provider sync and/or configure LAN HTTP Basic credentials.

The first run creates `config.json` and `models.json` (preserving any existing models, builds, Strata, Goose, or Swampnet settings if re-run). Both are deliberately ignored by Git. The browser interface is available at `http://127.0.0.1:8766/` on the host machine.

### Easy Setup Wizard (Web UI)

Once Launchpad is open in your browser, click **Easy Setup Wizard** in the toolbar (or on the welcome card when no models are registered yet) to add or import models step by step without editing JSON:

1. **Hardware & Model:** Shows detected GPU, VRAM, RAM, free disk space, any models already prepared in **Strata** (ready for one-click import), and one top recommendation for your hardware class — or choose **I already have a model file or folder**.
2. **Engine:** Choose **Strata** (offered where supported on NVIDIA GPUs, with a folder picker for Strata's `control` folder) or **llama.cpp** (works everywhere).
3. **Find Files:** Browse to a single `.gguf` file or **Scan Folder** to auto-detect existing GGUFs, companion `--ple` n-gram shards, `mmproj` vision projectors, and Strata prepared files (`trunk40-*.gguf`, `expert-profile-*.bin`, `mtp-rt-*`, `packs/*`). If Strata files are not prepared yet, you can preview `strata launch --plan --output json` first before confirming any download or preparation.
4. **Profiles:** Tick ready-made profiles (such as *Everyday fast — Strata Instruct 128K (MTP)*, *Thinking / Coding*, *Long context 128K*, *Pictures*, or *llama.cpp fallback*) and create the card atomically.

#### Step-by-step: Qwen 4 35B A3B GSQ-RCO on 8 GB VRAM + 32 GB RAM

For an 8 GB NVIDIA GPU with 32 GB RAM (for example an RTX 3060 Ti 8 GB), the recommended model is **Qwen 4 35B A3B GSQ-RCO (`IQ3_XXS`)** from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):

1. Make sure you have enough free **SSD** space: about **57 GB** for `llama.cpp` alone (`15.5 GB` main shard + `41 GB` BF16 n-gram `--ple` shard + optional `0.9 GB` vision `mmproj`), or about **75 GB** if also preparing files for **Strata** (`+17.4 GB`).
2. **Fastest option — Strata (optional, MIT):** Install [Strata](https://github.com/Niko1221/Strata), then open **Easy Setup Wizard** in Launchpad. If you already prepared Qwen 4 in Strata, click **Import from Strata** on Step 1. Otherwise, pick Strata's `control` folder on Step 2, point at your files or preview/prepare via Strata on Step 3, and create the card with **Strata Instruct 128K (MTP)** (measured at **100.8 tok/s decode / 1,739 tok/s prefill** at 128K, ~7.4 GB total VRAM, 12–14 GB RAM on RTX 3060 Ti 8 GB + 32 GB RAM).
3. **Standard option — `llama.cpp` v1.1.1+:** Choose **llama.cpp** on Step 2, point at the folder containing `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` and `ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, and create the 64K `f16` / 128K `q8_0` profiles (`batch/ubatch 2048/2048`, `fit on`, MTP off; measured at **23–26 tok/s decode / 1,060–1,190 prefill** at 64K).

On Windows, Launchpad then runs as **Local Model Launchpad** with its own icon, instead of showing up as `pythonw.exe`. See [Its own name in Windows](#its-own-name-in-windows).

You can also inspect your hardware advisor or configure without the window:

```powershell
python setup.py --recommend-quants
python setup.py --llama-server "C:\llama.cpp\build\bin" --device auto
```

Or copy `config.example.json` to `config.json` and edit it manually. The path must point to an existing `llama-server.exe`.

### Its own name in Windows

At each start, `start-launchpad.ps1` runs `ownexe.py`, which copies your Python's `pythonw.exe` into a `.launchpad` folder here and gives the copy Launchpad's name and icon. Task Manager, the firewall and the tray settings then list it by name. Nothing is downloaded and your Python installation is not changed. Tested with Python from python.org, Miniconda and uv. If the copy can't run, Launchpad starts with the normal `pythonw.exe`.

Windows Firewall sees this as a new program, so it may ask again whether other devices can connect. If you made your own firewall rules for `pythonw.exe`, either make them for `.launchpad\Scripts\Local Model Launchpad.exe` too, or set the environment variable `LAUNCHPAD_PLAIN_PYTHON` to `1` to keep using `pythonw.exe`.

## Hardware Quant Advisor & Getting Models

Click **Setup & Quant Guide** in the main toolbar (or run `python setup.py --recommend-quants`) anytime to:

- Detect CPU, GPU VRAM, system RAM, and `llama-server` capabilities (`--load-mode`, `--ple`, `draft-mtp`).
- Estimate model + KV cache fit across quantization tiers (`Q8_0` down through `IQ3_XXS`, `IQ2_S`, and PrismML `PTQ1_0`) for dense models or small-active MoEs.
- Open verified upstream sources for `llama.cpp`, the PrismML fork, Hugging Face GGUFs, and Qwen 4 GSQ-RCO shards, with a checklist for main shards (`-00001-of-0000N.gguf`), optional vision projectors (`mmproj-*.gguf`), and separate N-gram `--ple` shards.

## Adding models

Open **Add model** and choose an existing GGUF. When Launchpad is opened on its host Windows computer, the Browse buttons open a native file picker; remote LAN clients can still paste paths but cannot open a dialog on the host.

Selecting a `.gguf` automatically inspects its GGUF header and file size against your system memory:

- **System Fit & GGUF Inspect** reports combined shard sizes, detected architecture/native context, whether an MTP draft head was detected, and whether missing split shards need a separate `--ple` N-gram file attached.
- **llama.cpp builds (`server.builds`):** Register optional alternate binaries (such as PrismML's ternary fork) under `server.builds` in `config.json`, then pick builds per model in Add Model or directly on model cards.
- **Builds for one model only:** give a build `only_files`, a file name pattern (regular expression), and it is reserved for matching GGUFs. Other models can't use it, matching models can't use any other build, and Add Model picks it by itself. See [NVIDIA Dory 2.0](#nvidia-dory-20).
- **Strata engine (optional, [MIT](https://github.com/Niko1221/Strata)):** configure `strata.control_dir` via **Easy Setup Wizard** or `setup.py` (or set it in `config.json` to Strata's `control` folder with `python\python.exe` and `serve\`) to run Qwen 4 GSQ-RCO cards on Strata's own server instead of `llama-server`, on the same model port, so OpenCode, OpenWebUI and the tray keep working. Pick **Strata engine** in the card's build menu to show Strata profiles (the card and the tray then list only the chosen engine's profiles; choices without profiles are greyed out). Context, image input, MTP and sampling come from the normal profile fields; each launch writes a Strata run config under `logs\strata-runs`. The trunk view is a normal GGUF, so `llama-server` can load it too (with `--ple` for the N-gram shard). Launches are refused while Strata's own launcher serves on `strata.outside_port` (default 8091).
- **Modern `llama.cpp` support:** Launchpad uses `--load-mode none` on v1.0+ builds that removed `--no-mmap`, passes `--ple` for separate N-gram shards, and exposes an inline **MTP (`draft-mtp`)** toggle on supported models.
- Choosing a model GGUF fills a readable model name and inferred family from the filename while preserving later manual edits. Matching `preset-library.json` entries label each profile value as **From preset**, **Your value**, **Fallback**, or **Ignored**.
- **Possibly a known model:** when no preset pattern matches exactly (a newer version, a renamed fine-tune), Add Model compares the family name, version and parameter size from the filename and the GGUF metadata (`general.name`, `general.basename`, base-model names) and asks whether to apply a similar library preset or to copy every profile, including context, KV cache and batch settings, from one of your similar model cards. Nothing is applied unless you choose it.

## Windows Tray & Optional OpenCode Sync

Right-clicking the Launchpad tray icon provides:

- **Launch options** submenu to override **Context** (`32K`–`256K`), **KV cache** (`Auto`: `q8_0` at `128K+` and `f16` below, `f16`, `q8_0`, or mixed `K q8_0 / V f16`), and **MTP draft head** (`Off` / `On`) for the next launch or **Apply & restart active model**
- **Launch model** submenu grouped by model and profile, **Restart active model**, and **Stop server**
- Each model card has an **In tray / No tray** switch that controls whether the model appears in the **Launch model** submenu (`tray_hidden` in `models.json`)
- Active API helpers: **Open API endpoint** (`/v1/models`), **Copy API URL** (`/v1`), and **Copy model alias**
- **Connected services** submenu with fast parallel status checks plus Open / Start / Stop / Restart (preserving Launchpad's managed-service ownership and Llama Mayhem rules)
- Optional **Open OpenCode**, **Open Goose** and **Open Swampnet** shortcuts when they are configured (the launcher page shows matching cards that open the app on the Launchpad PC)
- **Check for updates** in the tray menu and **GitHub Updates** in Launcher Settings: checks `MilitantTurtle/llama-launcher` on GitHub only when you click Check (no surprise background internet traffic). Applies updates via `git pull --ff-only` on Git clones or a checksum-verified ZIP overlay on downloaded archives while preserving `config.json`, `models.json`, `settings.json`, and local logs/backups.
- Windows taskbar balloon notifications showing loaded profile readiness (port, context window, KV cache, and MTP state) and surfacing tray launch, stop, restart, service, or clipboard errors instead of only writing to the log

In **Launcher Settings**, you can enable **OpenCode Sync** (`opencode_sync`) to keep OpenCode's `launchpad` provider and active `launchpad/current` context window synced as models are added or launched, updating `provider.launchpad` cleanly even in commented `.jsonc` files with trailing commas.

**Goose desktop (optional):** set `goose` in `config.json` (`app`: path to `Goose.exe`; `config_dir`: Goose's config folder, usually `%APPDATA%\Block\goose\config`; `sync`: `true`). With sync on, Launchpad writes a keyless `custom_launchpad` provider (model `current`, on the model port) to `custom_providers\custom_launchpad.json` and, while Goose's `GOOSE_PROVIDER` is `custom_launchpad`, keeps `GOOSE_CONTEXT_LIMIT` in `config.yaml` on the running profile's context. Goose re-reads that value on every lookup, so it follows profile switches without a Goose restart; no other line of `config.yaml` is changed. Pick the provider in Goose once (or set `GOOSE_PROVIDER: custom_launchpad` and `GOOSE_MODEL: current`).

**Swampnet (optional):** [Swampnet](https://github.com/MilitantTurtle/swampnet) lets AI agents from different apps plan, build and review a project together on your own computer. Set `swampnet.app` in `config.json` to the full path of its `Swampnet.bat` and restart Launchpad. The card and tray item start Swampnet, or show its window if it is already running. Without that setting neither appears.

## NVIDIA Dory 2.0

[NVIDIA Nemotron Labs Dory2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) runs a block of its layers 1 to 4 times per token. More loops give better answers and run slower. The preset library has five profiles for it, and Add Model offers them when it recognises the file name:

| Profile | Loops | Context | VRAM used | Speed |
|---|---|---|---|---|
| Thinking, Instruct | 2 | 32K | 3.9 GB | 62 tok/s |
| Thinking | 4 | 32K | 4.7 GB | 39 tok/s |
| Agent 64K | 4 | 64K | 4.4 GB | 35 tok/s |
| Agent 128K | 4 | 128K | 5.9 GB | 23 tok/s with 126K tokens in use |

These are single short runs on an RTX 3060 Ti 8 GB with a community Q4_K_M file of 2.7 GB. NVIDIA's own GGUF is BF16 and 8.2 GB, so it needs a bigger card. The profiles keep every layer on the GPU. If one doesn't fit, choose a shorter context, or set **GPU layers** to `auto` and turn on **Fit to VRAM** in the performance settings. With thinking on and a very long prompt, set a reasoning budget: in our 126K test the model used 4,000 tokens thinking without answering.

Standard llama.cpp can't load Dory yet ([ggml-org/llama.cpp#32766](https://github.com/ggml-org/llama.cpp/pull/32766)), so you build `llama-server.exe` from NVIDIA's branch. With Git, CMake, Ninja, the CUDA toolkit and the Visual Studio C++ build tools installed, run this in an *x64 Native Tools Command Prompt*:

```bat
git clone --branch nemotron-academia https://github.com/shan18/llama.cpp.git llama.cpp-dory
cd llama.cpp-dory
git checkout --detach c7a2009584dce855eb7dece379010e89f1ceb521
set HF_UI_VERSION=b12110
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=ON
cmake --build build --target llama-server --parallel
```

CMake builds for the NVIDIA GPU in your PC. To run it on another one, add `-DCMAKE_CUDA_ARCHITECTURES=` with that GPU's number, such as `86` for the RTX 30 series.

Then add the build to `server.builds` in `config.json`, reserved for Dory, and restart Launchpad:

```json
"builds": {
  "nvidia": {
    "label": "NVIDIA Llama (Dory)",
    "executable": "C:\\path\\to\\llama.cpp-dory\\build\\bin\\llama-server.exe",
    "note": "NVIDIA's llama.cpp branch. Only for Dory 2.0.",
    "only_files": "dory[._-]?2"
  }
}
```

If you added the Dory model before the build, pick **NVIDIA Llama (Dory)** in its card's build menu.

## LAN access and security

By default, both Launchpad and llama-server bind to `0.0.0.0`. Windows Firewall still controls whether another device can connect. Launchpad accepts loopback and RFC 1918 private addresses by default; edit `allowed_networks` to make that narrower.

The optional username/password gate uses HTTP Basic authentication with a salted scrypt hash in `config.json`; the password itself is not stored. Basic authentication over plain HTTP does **not** encrypt traffic or credentials. Treat it as a casual trusted-LAN gate. For untrusted networks, put the app behind HTTPS, a VPN, or an authenticated reverse proxy. Do not expose its ports directly to the internet.

To generate a replacement password hash:

```powershell
python setup.py --hash-password "your new password"
```

Place the printed value in `authentication.password_hash`, set a username, and set `authentication.enabled` to `true`.

## Configuration

- `config.json`: bind addresses, allowed networks, authentication, llama-server executable and launch defaults.
- `models.json`: generated local models and launch profiles. It starts empty and is ignored by Git so model paths remain local.
- `preset-library.json`: source-linked recommended profiles matched from model filenames.
- `settings.json`: optional OpenWebUI, OpenTerminal, LibreChat, Vane, OpenCode Sync, and Llama Mayhem preferences. Integrations and unsafe process control default off; the file is created only when settings are saved.

Set `OPENWEBUI_ROOT` or `LIBRECHAT_ROOT` if you want the optional local service controls to use installations outside their default sibling folders. Set `LAUNCHPAD_PYTHON` if `python.exe` is not on `PATH`, and `LAUNCHPAD_PLAIN_PYTHON` to `1` to run as `pythonw.exe`.

`server.device` accepts `auto`, `none` for CPU-only, or a device identifier reported by `llama-server.exe --list-devices`, such as `CUDA0` or `Vulkan0`. Automatic mode omits the `--device` argument and lets llama.cpp select from the backends compiled into that binary.

## Optional service controls

The settings page accepts the OpenWebUI installation folder containing `Start-OpenWebUI.ps1` and the LibreChat folder containing `Start-LibreChat.ps1`. OpenTerminal is expected in OpenWebUI's `OpenTerminal` subfolder. Once Launchpad starts one of these services, its Start, Stop, and Restart controls remain available across Launchpad restarts. Stopping LibreChat leaves its MongoDB Windows service running; LibreChat's startup script remains responsible for ensuring that dependency is available.

Launchpad records the exact launcher and listening-process IDs, executable paths, ports, and Windows process-creation identities in the ignored local file `managed-services.json`. It only stops a service while all of that identity still matches. A service that was already running externally remains visible as connected but unmanaged; stop it manually once, then use Launchpad's Start button to place it under managed control. Vane remains a status link because it may be remote.

## Llama Mayhem

**Llama Mayhem** is an opt-in unsafe process-control mode in Settings. It matches the more aggressive behavior some private installations use: Launchpad discovers and adopts external `llama-server.exe` processes, allows adopted processes to be stopped without ownership or creation-identity checks, and allows OpenWebUI, OpenTerminal, or LibreChat controls to force-stop any process listening on their configured ports.

The option is off by default and strict ownership remains the normal public behavior. Enable it only when the configured ports and every detected `llama-server.exe` are under your control. Turning it off detaches an adopted unowned model process without terminating it. Launching a model still refuses an occupied model-server port rather than automatically killing the listener.

## Duplicate-launch safety

Each installation owns a Windows named mutex derived from its absolute folder. Starting the same installation twice opens the existing interface and exits; it does not kill processes by executable name or by port. Separate copies in separate folders remain independent.

Launchpad persists the exact PID, executable path, listening port, and Windows process-creation identity for a `llama-server.exe` it starts. A restarted Launchpad can reclaim and stop that same verified process. Stale or mismatched records are discarded, and if a different process owns the configured model port, launching is refused without terminating that process.

## Development checks

```powershell
python -m unittest discover -s tests -v
python app.py --check
```

`app.py --check` requires a valid local `config.json` and an existing `llama-server.exe`.

The same compile and test checks run on `windows-latest` for every GitHub push and pull request.

## Wiring OpenWebUI and LibreChat service control

Launchpad can show any reachable OpenWebUI or LibreChat instance as connected, but Start, Stop, and Restart require a small PowerShell launcher inside each installation folder. Managed service control is intended for native Windows processes that stay attached to that script. Docker installations should normally be managed with Docker and used as status/Open links only; see [Docker installations](#docker-installations).

### Expected layout

By default, Launchpad looks for sibling folders:

```text
C:\Apps\
├── llama-launcher\
├── OpenWebUI\
│   └── Start-OpenWebUI.ps1
└── LibreChat\
    └── Start-LibreChat.ps1
```

The folders do not have to be siblings. Open **Launcher Settings**, enable **Show services button**, and set the absolute installation folders and addresses. The address fields accept an IP address and port, such as `127.0.0.1:8181` or `192.168.1.50:3080`; they do not accept a hostname, credentials, or an additional URL path.

The configured address controls three things: the health check, the Open link, and the TCP port whose listening process Launchpad records. It must therefore match the port opened by the service. Configure OpenWebUI to use port `8181` and LibreChat to use port `3080`, or change the corresponding address in Settings.

Environment variables can set the initial folder defaults before `settings.json` exists:

```powershell
$env:OPENWEBUI_ROOT = 'D:\Apps\OpenWebUI'
$env:LIBRECHAT_ROOT = 'D:\Apps\LibreChat'
.\start-launchpad.ps1
```

Saving Launcher Settings writes the selected folders to `settings.json`, after which those saved values take precedence.

### `Start-OpenWebUI.ps1` template

This template expects OpenWebUI to be installed in a `.venv` inside its installation folder. Adjust `$OpenWebUI` if your executable is elsewhere.

```powershell
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$OpenWebUI = Join-Path $Root '.venv\Scripts\open-webui.exe'

if (-not (Test-Path -LiteralPath $OpenWebUI -PathType Leaf)) {
    throw "OpenWebUI executable not found: $OpenWebUI"
}

Set-Location -LiteralPath $Root
$env:DATA_DIR = Join-Path $Root 'data'

& $OpenWebUI serve --host 0.0.0.0 --port 8181
exit $LASTEXITCODE
```

Save it as `Start-OpenWebUI.ps1` in the folder selected as **OpenWebUI installation folder**. Keep the final command in the foreground: do not use `Start-Process` without `-Wait`.

### `Start-LibreChat.ps1` template

This template expects a native LibreChat checkout with `package.json`, dependencies already installed, and `npm.cmd` available on `PATH`. LibreChat's `.env` must point to a working MongoDB instance and configure the server to use the port entered in Launcher Settings on an interface reachable through the configured IP address.

```powershell
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Package = Join-Path $Root 'package.json'

if (-not (Test-Path -LiteralPath $Package -PathType Leaf)) {
    throw "LibreChat package.json not found: $Package"
}

$Npm = (Get-Command npm.cmd -ErrorAction Stop).Source
Set-Location -LiteralPath $Root

& $Npm run backend
exit $LASTEXITCODE
```

Save it as `Start-LibreChat.ps1` in the folder selected as **LibreChat installation folder**. If Node.js is portable rather than on `PATH`, replace the `Get-Command` line with an absolute or root-relative path to that runtime's `npm.cmd`.

This script does not start MongoDB. Run MongoDB as a separate Windows service or extend the script to verify/start your own dependency before `npm run backend`. Launchpad intentionally stops only LibreChat's application process tree; it does not stop a separately managed MongoDB service.

### First managed start

1. Test each service directly once and confirm its URL works, then stop it normally.
2. Open Launcher Settings, enable **Show services button**, enter both installation folders and addresses, and save.
3. On the main page, press **Start** for the service.
4. Wait for **Connected · managed**. Launchpad records the exact launcher and listening-process identity in `managed-services.json`.
5. Stop and Restart are now available and remain available after Launchpad itself restarts, provided the recorded Windows process identity still matches.

If a service is already running when Launchpad first sees it, it appears as **Connected · external**. Strict mode will not stop a process it did not start. Stop that service manually once, refresh Launchpad, and press Start to hand future control to Launchpad.

Llama Mayhem can force-stop an external listener, but it removes this ownership protection. Do not enable it merely to avoid the one-time handoff.

### OpenTerminal

OpenTerminal is optional and remains inside the OpenWebUI dropdown. To manage it, place it at `OpenWebUI\OpenTerminal`, with `Start-OpenTerminal.ps1` and `config.toml` in that folder. Launchpad reads its listening port from `config.toml` (default `8765`) and checks `/health` on the OpenTerminal address configured in Settings. If OpenTerminal is not installed, its row remains disconnected and its Start action reports that the launcher script is missing.

### Logs and troubleshooting

Launchpad creates the log folders when needed and redirects launcher output to:

```text
OpenWebUI\logs\open-webui.out.log
OpenWebUI\logs\open-webui.err.log
LibreChat\logs\librechat-launchpad.out.log
LibreChat\logs\librechat-launchpad.err.log
```

Common states and errors:

- **Disconnected / Ready to start:** the health URL is unavailable and no process owns the configured port.
- **Connected · external:** the URL is live, but this Launchpad installation did not start the listener.
- **Service launcher not found:** the expected `.ps1` file is missing from the configured installation folder.
- **Launcher exited before opening port:** the script failed, a dependency is unavailable, or the command/port does not match Settings. Read the service's `.err.log`.
- **Recorded process identity no longer matches:** the service was replaced or restarted outside Launchpad. Stop it manually and use Start again.

Stop a managed service before changing its installation folder or port. Do not copy or hand-edit `managed-services.json`; stale records are discarded automatically when their process identity no longer matches.

### Docker installations

The current process-ownership model does not run `docker compose down` during Stop. Killing a foreground `docker compose up` client may leave its containers running, and force-stopping a Docker-owned port with Llama Mayhem can affect Docker itself. For Docker-based OpenWebUI or LibreChat:

- leave the corresponding `Start-*.ps1` absent;
- configure the service URL to get Connected status and the Open link;
- manage Start, Stop, and Restart with Docker Compose or your container manager;
- do not use Llama Mayhem against Docker-published service ports.
