from __future__ import annotations

import argparse
import atexit
import base64
import binascii
import copy
import ctypes
from ctypes import wintypes
import hashlib
import hmac
import ipaddress
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import tomllib
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import platform
import struct
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

import updater as github_updater
import version as app_version
import wizard as setup_wizard


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"


def _resolve_data_dir() -> Path:
    override = os.environ.get("LAUNCHPAD_DATA_DIR", "").strip()
    if override:
        return Path(override).resolve()
    candidate = APP_DIR / "data"
    if (candidate / "config.json").is_file() or (candidate / "settings.json").is_file():
        return candidate
    return APP_DIR


DATA_DIR = _resolve_data_dir()
CONFIG_PATH = DATA_DIR / "config.json"
SETTINGS_PATH = DATA_DIR / "settings.json"
PRESET_LIBRARY_PATH = APP_DIR / "preset-library.json"
SETTINGS_BACKUP_DIR = DATA_DIR / "settings-backups"
LOG_DIR = Path(os.environ.get("QWEN_LAUNCHER_LOG_DIR", str(DATA_DIR / "logs"))).resolve()
PID_PATH = Path(os.environ.get("QWEN_LAUNCHER_PID_PATH", str(DATA_DIR / "web-launcher.pid"))).resolve()
ACTIVE_MODEL_PATH = Path(os.environ.get("QWEN_LAUNCHER_ACTIVE_MODEL_PATH", str(DATA_DIR / "active-model.json"))).resolve()
MANAGED_SERVICES_PATH = Path(os.environ.get("QWEN_LAUNCHER_MANAGED_SERVICES_PATH", str(DATA_DIR / "managed-services.json"))).resolve()
DEFAULT_OPENWEBUI_ROOT = Path(os.environ.get("OPENWEBUI_ROOT", str(APP_DIR.parent / "OpenWebUI"))).resolve()
DEFAULT_LIBRECHAT_ROOT = Path(os.environ.get("LIBRECHAT_ROOT", str(APP_DIR.parent / "LibreChat"))).resolve()
POWERSHELL_EXE = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"

SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repeat_penalty",
)
DEFAULT_SAMPLING = {
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}
CACHE_TYPES = ("f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
PERFORMANCE_KEYS = (
    "cache_type_k", "cache_type_v", "batch_size", "ubatch_size", "parallel",
    "fit", "fit_target", "flash_attention", "gpu_layers",
)
GENERATION_KEYS = ("n_predict", "reasoning", "reasoning_budget", "reasoning_preserve")
MTP_DEFAULT_DRAFT_N_MAX = 3
# Strata engine (optional, a second inference engine beside llama.cpp). A profile with "engine": "strata" is served
# by Strata's own server (python -m serve.server) on the same model port, from files prepared once by Strata's tools
# (the trunk-view GGUF, the pack and the MTP drafter runtime). The trunk view is a normal GGUF that llama.cpp also
# loads, so one file can serve both engines. Off until config.json sets strata.control_dir.
ENGINES = ("llama.cpp", "strata")
STRATA_ENGINE_REFERENCE = "component:strata-q4-lite"
STRATA_ARCH = "qwen4exp_q4_lite"
STRATA_DEFAULT_MTP_SPEC = 3
STRATA_DEFAULT_OUTSIDE_PORT = 8091
STRATA_KV_TYPES = ("int8", "f16")
STRATA_EFFORTS = ("low", "high", "xhigh")
STRATA_OPTION_DEFAULTS = {
    "kv": "int8",
    "kv_resident": 16384,
    "prefill": 4096,
    "vram_reserve_mib": 512,
    "expert_cache": "auto",
    "effort": "high",
}


def profile_engine(profile: dict) -> str:
    return profile.get("engine") or "llama.cpp"


def profile_mtp_available(model: dict, profile: dict) -> bool:
    """MTP for this profile: Strata needs the card's prepared drafter runtime, llama.cpp the in-file MTP head."""
    if profile_engine(profile) == "strata":
        return bool((model.get("strata") or {}).get("mtp_path"))
    return bool(model.get("mtp_supported", False))


def model_engine(model: dict) -> str:
    """The engine chosen for a card in its build menu: "strata" (only with a strata block), else llama.cpp."""
    return "strata" if model.get("engine") == "strata" and model.get("strata") else "llama.cpp"


def engine_profiles(model: dict) -> list[dict]:
    """The card's profiles for its chosen engine (all profiles when it has none for that engine)."""
    engine = model_engine(model)
    return [profile for profile in model["profiles"] if profile_engine(profile) == engine] or list(model["profiles"])


def strata_options(profile: dict) -> dict:
    return {**STRATA_OPTION_DEFAULTS, **(profile.get("strata") or {})}


SERVER_BUILD_ID_PATTERN = r"[a-z0-9][a-z0-9-]{0,31}"
OPENCODE_PROVIDER_ID = "launchpad"
CUSTOM_OPTION_SPECS = {
    "vision": {"type": bool},
    "mtp": {"type": bool},
    "context": {"type": int, "minimum": 512, "maximum": 1_010_000},
    "temperature": {"type": float, "minimum": 0.0, "maximum": 5.0},
    "top_p": {"type": float, "minimum": 0.0, "maximum": 1.0},
    "top_k": {"type": int, "minimum": 0, "maximum": 1000},
    "min_p": {"type": float, "minimum": 0.0, "maximum": 1.0},
    "presence_penalty": {"type": float, "minimum": -2.0, "maximum": 2.0},
    "repeat_penalty": {"type": float, "minimum": 0.0, "maximum": 5.0},
    "n_predict": {"type": int, "minimum": -1, "maximum": 1_010_000},
    "reasoning": {"type": str, "choices": ("on", "off", "auto")},
    "reasoning_budget": {"type": int, "minimum": -1, "maximum": 1_010_000},
    "reasoning_preserve": {"type": str, "choices": ("auto", "on", "off")},
    "cache_type_k": {"type": str, "choices": CACHE_TYPES},
    "cache_type_v": {"type": str, "choices": CACHE_TYPES},
    "batch_size": {"type": int, "minimum": 1, "maximum": 131_072},
    "ubatch_size": {"type": int, "minimum": 1, "maximum": 131_072},
    "parallel": {"type": int, "minimum": 1, "maximum": 64},
    "fit": {"type": str, "choices": ("on", "off")},
    "fit_target": {"type": int, "minimum": 0, "maximum": 65_536},
    "flash_attention": {"type": str, "choices": ("on", "off", "auto")},
    "gpu_layers": {"type": "gpu_layers"},
}


def performance_defaults(server: dict) -> dict:
    return {
        "cache_type_k": server.get("cache_type_k", "f16"),
        "cache_type_v": server.get("cache_type_v", "f16"),
        "batch_size": server["batch_size"],
        "ubatch_size": server["ubatch_size"],
        "parallel": server["parallel"],
        "fit": server["fit"],
        "fit_target": server.get("fit_target", 1024),
        "flash_attention": server["flash_attention"],
        "gpu_layers": server["gpu_layers"],
    }


def generation_defaults(profile: dict) -> dict:
    return {
        "n_predict": profile.get("n_predict", -1),
        "reasoning": profile["reasoning"],
        "reasoning_budget": profile.get("reasoning_budget", -1),
        "reasoning_preserve": profile.get("reasoning_preserve", "auto"),
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def password_hash(password: str, *, salt: bytes | None = None) -> str:
    if not isinstance(password, str) or not password:
        raise ValueError("Password cannot be empty")
    salt = salt or secrets.token_bytes(16)
    n, r, p = 16_384, 8, 1
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${salt.hex()}${digest.hex()}"


def password_matches(password: str, encoded: str) -> bool:
    try:
        algorithm, n, r, p, salt, expected = encoded.split("$", 5)
        if algorithm != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(bytes.fromhex(expected)),
        )
        return hmac.compare_digest(digest.hex(), expected)
    except (AttributeError, TypeError, ValueError):
        return False


def instance_mutex_name(app_dir: Path = APP_DIR) -> str:
    identity = str(app_dir.resolve()).casefold().encode("utf-8")
    return f"Local\\LocalModelLaunchpad-{hashlib.sha256(identity).hexdigest()[:24]}"


def acquire_single_instance(app_dir: Path = APP_DIR) -> tuple[bool, int | None]:
    if os.name != "nt":
        return True, None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    handle = kernel32.CreateMutexW(None, False, instance_mutex_name(app_dir))
    if not handle:
        raise ctypes.WinError()
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return False, None
    return True, int(handle)


def release_single_instance(handle: int | None) -> None:
    if os.name == "nt" and handle:
        ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))


def slugify(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return value[:64] or "model"


def normalize_service_url(raw_value, label: str) -> str:
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"{label} address is required")
    value = raw_value.strip()
    if "://" not in value:
        value = f"http://{value}"
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
        raise ValueError(f"{label} address must use http or https without credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError(f"{label} address must contain only an IP address and port")
    try:
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{label} address must contain a valid IP address and port") from exc
    if port is None or not 1 <= port <= 65535:
        raise ValueError(f"{label} address must include a port between 1 and 65535")
    host = f"[{address}]" if address.version == 6 else str(address)
    return f"{parsed.scheme}://{host}:{port}"


def validate_server_executable(raw_value) -> str:
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError("llama-server executable path is required")
    path = Path(raw_value.strip().strip('"')).resolve()
    if not path.is_absolute() or path.name.lower() != "llama-server.exe":
        raise ValueError("Executable must be an absolute path to llama-server.exe")
    if not path.is_file():
        raise FileNotFoundError(f"llama-server executable not found: {path}")
    return str(path)


def normalize_service_root(raw_value, label: str) -> str:
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"{label} folder is required")
    path = Path(raw_value.strip().strip('"')).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} folder must be an absolute path")
    return str(path.resolve())


def normalize_optional_path(raw_value, label: str) -> str:
    if raw_value in (None, ""):
        return ""
    if not isinstance(raw_value, str):
        raise ValueError(f"{label} must be a path string")
    value = raw_value.strip().strip('"')
    if not value:
        return ""
    if len(value) > 1000 or "\n" in value or "\r" in value or "\0" in value:
        raise ValueError(f"{label} path is invalid")
    return str(Path(value).expanduser())


def load_server_builds(raw_builds) -> dict[str, dict]:
    """Load optional alternate llama.cpp builds (for example PrismML ternary builds)."""
    if raw_builds in (None, {}):
        return {}
    if not isinstance(raw_builds, dict):
        raise ValueError("server.builds must be a JSON object")
    builds: dict[str, dict] = {}
    for build_id, spec in raw_builds.items():
        if not isinstance(build_id, str) or build_id in ("default", "strata") or not re.fullmatch(SERVER_BUILD_ID_PATTERN, build_id):
            raise ValueError(f"Invalid server build id: {build_id!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"server.builds.{build_id} must be a JSON object")
        raw_exe = spec.get("executable")
        if not isinstance(raw_exe, str) or not raw_exe.strip():
            raise ValueError(f"server.builds.{build_id}.executable is required")
        executable_path = Path(raw_exe.strip().strip('"')).expanduser()
        if not executable_path.is_absolute() or executable_path.name.lower() not in {"llama-server.exe", "llama-server"}:
            raise ValueError(f"server.builds.{build_id}.executable must be an absolute path to llama-server")
        label = spec.get("label") or build_id
        if not isinstance(label, str) or not label.strip() or len(label.strip()) > 60:
            raise ValueError(f"server.builds.{build_id}.label is invalid")
        note = spec.get("note", "")
        if not isinstance(note, str) or len(note) > 200:
            raise ValueError(f"server.builds.{build_id}.note must be a string up to 200 characters")
        only_files = spec.get("only_files", "")
        if not isinstance(only_files, str) or len(only_files) > 200:
            raise ValueError(f"server.builds.{build_id}.only_files must be a file name pattern")
        try:
            re.compile(only_files)
        except re.error as error:
            raise ValueError(f"server.builds.{build_id}.only_files is not a valid pattern: {error}") from None
        builds[build_id] = {
            "label": label.strip(),
            "executable": str(executable_path),
            "note": note.strip(),
            "only_files": only_files,
        }
    return builds


def check_build_for_file(builds: dict, build_id: str, model_path: str) -> None:
    """A build with `only_files` is tied to the matching GGUFs: no other model can use it, and they need it."""
    filename = Path(model_path).name
    for other_id, build in builds.items():
        pattern = build.get("only_files")
        if not pattern:
            continue
        matches = re.search(pattern, filename, re.IGNORECASE) is not None
        if other_id == build_id and not matches:
            raise ValueError(f"The {build['label']} build is reserved for its own models and cannot run {filename}")
        if other_id != build_id and matches:
            raise ValueError(f"{filename} needs the {build['label']} build")


def load_opencode_settings(raw_opencode: dict | None, user_settings: dict | None = None) -> dict | None:
    user_settings = user_settings or {}
    has_user_keys = any(k in user_settings for k in ("opencode_sync", "opencode_config_path", "opencode_app_path"))
    if has_user_keys:
        sync_flag = bool(user_settings.get("opencode_sync", False))
        cfg_path = normalize_optional_path(user_settings.get("opencode_config_path", ""), "OpenCode config")
        app_path = normalize_optional_path(user_settings.get("opencode_app_path", ""), "OpenCode desktop app")
    elif raw_opencode in (None, {}):
        return None
    else:
        if not isinstance(raw_opencode, dict):
            raise ValueError("opencode config must be a JSON object")
        sync_flag = bool(raw_opencode.get("sync", False))
        cfg_path = normalize_optional_path(raw_opencode.get("config_path", ""), "OpenCode config")
        app_path = normalize_optional_path(raw_opencode.get("app", ""), "OpenCode desktop app")
    if sync_flag and not cfg_path:
        raise ValueError("opencode_config_path is required when OpenCode sync is enabled")
    if not sync_flag and not cfg_path and not app_path:
        return None
    return {
        "config_path": Path(cfg_path) if cfg_path else None,
        "app": app_path,
        "sync": sync_flag,
    }


OPENCODE_APP_NAMES = ("opencode-desktop.exe", "OpenCode.exe")


def resolve_opencode_app(configured: str) -> str | None:
    """The configured OpenCode desktop exe, else another known name in the same folder (OpenCode's updates
    renamed OpenCode.exe to opencode-desktop.exe in December 2026)."""
    path = Path(configured)
    if path.is_file():
        return str(path)
    for name in OPENCODE_APP_NAMES:
        candidate = path.parent / name
        if candidate.is_file():
            return str(candidate)
    return None


def strip_jsonc(text: str) -> tuple[str, bool]:
    """Remove // and /* */ comments and trailing commas outside strings. Returns (json_text, changed)."""
    out: list[str] = []
    index, length, in_string, changed = 0, len(text), False, False
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if char == "\\" and index + 1 < length:
                out.append(text[index + 1])
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if text.startswith("//", index):
            end = text.find("\n", index)
            index = length if end == -1 else end
            changed = True
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = length if end == -1 else end + 2
            changed = True
            continue
        out.append(char)
        index += 1
    stripped = "".join(out)
    without_commas = re.sub(r",(\s*[}\]])", r"\1", stripped)
    return without_commas, changed or without_commas != stripped


def _skip_jsonc_ws_and_comments(text: str, pos: int) -> int:
    length = len(text)
    while pos < length:
        char = text[pos]
        if char in " \t\r\n":
            pos += 1
        elif text.startswith("//", pos):
            nl = text.find("\n", pos + 2)
            pos = length if nl == -1 else nl + 1
        elif text.startswith("/*", pos):
            end = text.find("*/", pos + 2)
            if end == -1:
                raise ValueError("Unterminated block comment in JSONC")
            pos = end + 2
        else:
            break
    return pos


def _scan_jsonc_string(text: str, pos: int) -> tuple[str, int]:
    if pos >= len(text) or text[pos] != '"':
        raise ValueError("Expected JSON string")
    i = pos + 1
    length = len(text)
    while i < length:
        char = text[i]
        if char == "\\":
            i += 2
        elif char == '"':
            return json.loads(text[pos : i + 1]), i + 1
        else:
            i += 1
    raise ValueError("Unterminated string in JSONC")


def _scan_jsonc_value_end(text: str, pos: int) -> int:
    length = len(text)
    if pos >= length:
        raise ValueError("Expected JSON value")
    first = text[pos]
    if first == '"':
        _, end = _scan_jsonc_string(text, pos)
        return end
    if first in "{[":
        depth = 0
        i = pos
        while i < length:
            char = text[i]
            if char == '"':
                _, i = _scan_jsonc_string(text, i)
                continue
            if text.startswith("//", i):
                nl = text.find("\n", i + 2)
                i = length if nl == -1 else nl + 1
                continue
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                if end == -1:
                    raise ValueError("Unterminated block comment in JSONC")
                i = end + 2
                continue
            if char in "{[":
                depth += 1
            elif char in "}]":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        raise ValueError("Unterminated container in JSONC")
    i = pos
    while i < length and text[i] not in " \t\r\n,}]/" and not text.startswith("//", i) and not text.startswith("/*", i):
        i += 1
    if i == pos:
        raise ValueError("Invalid JSON value token")
    return i


def _scan_jsonc_object_members(text: str, open_brace_pos: int) -> tuple[list[tuple[str, int, int, int, int, bool]], int]:
    if open_brace_pos >= len(text) or text[open_brace_pos] != "{":
        raise ValueError("Expected '{'")
    members: list[tuple[str, int, int, int, int, bool]] = []
    pos = _skip_jsonc_ws_and_comments(text, open_brace_pos + 1)
    length = len(text)
    while pos < length:
        if text[pos] == "}":
            return members, pos
        key_start = pos
        key_str, pos = _scan_jsonc_string(text, pos)
        pos = _skip_jsonc_ws_and_comments(text, pos)
        if pos >= length or text[pos] != ":":
            raise ValueError("Expected ':' after object key in JSONC")
        val_start = _skip_jsonc_ws_and_comments(text, pos + 1)
        val_end = _scan_jsonc_value_end(text, val_start)
        after_val = _skip_jsonc_ws_and_comments(text, val_end)
        if after_val < length and text[after_val] == ",":
            has_comma = True
            after_comma_pos = after_val + 1
            pos = _skip_jsonc_ws_and_comments(text, after_comma_pos)
        else:
            has_comma = False
            after_comma_pos = val_end
            pos = after_val
        members.append((key_str, key_start, val_start, val_end, after_comma_pos, has_comma))
    raise ValueError("Unterminated object in JSONC")


def _jsonc_line_indent(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    match = re.match(r"[ \t]*", text[line_start:pos])
    return match.group(0) if match else ""


def _format_jsonc_value(value: object, indent_str: str, newline: str) -> str:
    rendered = json.dumps(value, ensure_ascii=False, indent=2)
    return f"{newline}{indent_str}".join(rendered.splitlines())


def _upsert_jsonc_object_member(text: str, open_brace_pos: int, key_name: str, value: object, newline: str) -> str:
    members, close_brace_pos = _scan_jsonc_object_members(text, open_brace_pos)
    matching = [m for m in members if m[0] == key_name]
    if matching:
        _, key_start, val_start, val_end, _, _ = matching[-1]
        entry_indent = _jsonc_line_indent(text, key_start)
        formatted = _format_jsonc_value(value, entry_indent, newline)
        return text[:val_start] + formatted + text[val_end:]

    brace_indent = _jsonc_line_indent(text, open_brace_pos)
    key_json = json.dumps(key_name, ensure_ascii=False)
    if members:
        _, prev_key_start, _, prev_val_end, prev_after_comma, prev_has_comma = members[-1]
        if "\n" in text[open_brace_pos:prev_key_start]:
            entry_indent = _jsonc_line_indent(text, prev_key_start)
        else:
            entry_indent = brace_indent + "  "
        comma_suffix = "," if prev_has_comma else ""
        formatted = _format_jsonc_value(value, entry_indent, newline)
        close_line_start = text.rfind("\n", prev_after_comma, close_brace_pos)
        if close_line_start != -1:
            insert_pos = close_line_start - 1 if (close_line_start > 0 and text[close_line_start - 1] == "\r") else close_line_start
            snippet = f"{newline}{entry_indent}{key_json}: {formatted}{comma_suffix}"
        else:
            insert_pos = close_brace_pos
            snippet = f"{newline}{entry_indent}{key_json}: {formatted}{comma_suffix}{newline}{brace_indent}"
        updated = text[:insert_pos] + snippet + text[insert_pos:]
        if not prev_has_comma:
            updated = updated[:prev_val_end] + "," + updated[prev_val_end:]
        return updated

    entry_indent = brace_indent + "  "
    formatted = _format_jsonc_value(value, entry_indent, newline)
    close_line_start = text.rfind("\n", open_brace_pos, close_brace_pos)
    if close_line_start != -1:
        insert_pos = close_line_start - 1 if (close_line_start > 0 and text[close_line_start - 1] == "\r") else close_line_start
        snippet = f"{newline}{entry_indent}{key_json}: {formatted}"
    else:
        insert_pos = close_brace_pos
        snippet = f"{newline}{entry_indent}{key_json}: {formatted}{newline}{brace_indent}"
    return text[:insert_pos] + snippet + text[insert_pos:]


def _patch_jsonc_launchpad_provider(original: str, provider: dict) -> str:
    """Splice Launchpad's provider entry into a JSONC config while preserving comments and trailing commas."""
    newline = "\r\n" if "\r\n" in original else "\n"
    root_start = _skip_jsonc_ws_and_comments(original, 1 if original.startswith("\ufeff") else 0)
    if root_start >= len(original) or original[root_start] != "{":
        raise ValueError("OpenCode config root is not a JSON object")
    root_members, _ = _scan_jsonc_object_members(original, root_start)
    provider_members = [m for m in root_members if m[0] == "provider"]
    if not provider_members:
        return _upsert_jsonc_object_member(original, root_start, "provider", {OPENCODE_PROVIDER_ID: provider}, newline)
    _, _, prov_val_start, prov_val_end, _, _ = provider_members[-1]
    if original[prov_val_start:prov_val_end].startswith("{"):
        return _upsert_jsonc_object_member(original, prov_val_start, OPENCODE_PROVIDER_ID, provider, newline)
    return _upsert_jsonc_object_member(original, root_start, "provider", {OPENCODE_PROVIDER_ID: provider}, newline)


def sync_opencode_config(
    opencode: dict | None,
    models: list[dict],
    server_port: int,
    *,
    active_context: int | None = None,
) -> bool:
    """Write/refresh OpenCode's 'launchpad' provider from the registry without altering other config or comments."""
    if not opencode or not opencode.get("sync") or not opencode.get("config_path"):
        return False
    path = Path(opencode["config_path"])
    if not path.is_file():
        LOGGER.warning("OpenCode config not found, skipping sync: %s", path)
        return False
    with path.open("r", encoding="utf-8", newline="") as handle:
        original = handle.read()
    json_text, had_comments = strip_jsonc(original)
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        LOGGER.warning("OpenCode config is not valid JSON; skipping sync: %s", path)
        return False
    if not isinstance(data, dict):
        return False
    contexts = [int(model["context"]) for model in models] or [32768]
    current_context = int(active_context) if active_context else max(contexts)
    current_output = min(32768, max(1024, current_context // 2))
    entries: dict[str, dict] = {
        "current": {
            "name": "Launchpad: loaded model",
            "limit": {"context": current_context, "output": current_output},
        },
    }
    for model in models:
        context = int(model["context"])
        entries[model["alias"]] = {
            "name": f"Launchpad: {model['name']}",
            "limit": {"context": context, "output": min(32768, max(1024, context // 2))},
        }
    provider = {
        "name": "Local Model Launchpad",
        "npm": "@ai-sdk/openai-compatible",
        "options": {
            "baseURL": f"http://127.0.0.1:{server_port}/v1",
            "timeout": 3600000,
            "chunkTimeout": 3600000,
        },
        "models": entries,
    }
    providers = data.get("provider")
    if providers is None:
        providers = data["provider"] = {}
    if not isinstance(providers, dict):
        LOGGER.warning("OpenCode config 'provider' is not an object; skipping sync")
        return False
    if providers.get(OPENCODE_PROVIDER_ID) == provider:
        return False
    if had_comments:
        try:
            patched = _patch_jsonc_launchpad_provider(original, provider)
            verify_text, _ = strip_jsonc(patched)
            verified = json.loads(verify_text)
        except (ValueError, json.JSONDecodeError) as error:
            LOGGER.warning("OpenCode config has comments that could not be patched safely (%s); skipping sync: %s", error, path)
            return False
        if not isinstance(verified, dict) or (verified.get("provider") or {}).get(OPENCODE_PROVIDER_ID) != provider:
            LOGGER.warning("OpenCode JSONC patch verification failed; skipping sync: %s", path)
            return False
        if patched == original:
            return False
    else:
        providers[OPENCODE_PROVIDER_ID] = provider
    original_backup = path.with_name(path.name + ".launchpad-original")
    if not original_backup.exists():
        shutil.copy2(path, original_backup)
    temp_path = path.with_name(path.name + ".tmp")
    if had_comments:
        with temp_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(patched)
    else:
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    os.replace(temp_path, path)
    LOGGER.info("Synced OpenCode provider '%s' with %s models: %s", OPENCODE_PROVIDER_ID, len(entries), path)
    return True


def open_opencode_app(opencode: dict | None, open_path=None) -> str:
    """Start OpenCode desktop on this PC (tray menu and the launcher page's OpenCode card)."""
    launcher = open_path or getattr(os, "startfile", None)
    if launcher is None:
        raise RuntimeError("Launching apps directly is only supported on Windows")
    configured_app = (opencode or {}).get("app") or ""
    opencode_app = resolve_opencode_app(configured_app) if configured_app else None  # looked up on every click: updates rename the exe
    if not opencode_app:
        raise FileNotFoundError(
            f"OpenCode not found in {Path(configured_app).parent}" if configured_app else "OpenCode not found: opencode.app is not set"
        )
    launcher(opencode_app)  # noqa: S606 - user-configured local app
    return opencode_app


def resolve_goose_app(goose: dict | None) -> str | None:
    """Goose desktop's exe from config.json `goose.app`, if it is installed there."""
    app_path = (goose or {}).get("app") or ""
    return app_path if app_path and Path(app_path).is_file() else None


def open_goose_app(goose: dict | None, open_path=None) -> str:
    """Start Goose desktop on this PC (tray menu and the launcher page's Goose card)."""
    launcher = open_path or getattr(os, "startfile", None)
    if launcher is None:
        raise RuntimeError("Launching apps directly is only supported on Windows")
    app_path = resolve_goose_app(goose)  # looked up on every click, like OpenCode
    if not app_path:
        raise FileNotFoundError(f"Goose not found: {(goose or {}).get('app') or 'goose.app is not set'}")
    launcher(app_path)  # noqa: S606 - user-configured local app
    return app_path


def load_swampnet_settings(raw) -> dict | None:
    """Optional Swampnet shortcut (tray menu and launcher page). Off unless config.json sets `swampnet.app`."""
    if raw in (None, {}):
        return None
    if not isinstance(raw, dict):
        raise ValueError("swampnet config must be a JSON object")
    app_path = normalize_optional_path(raw.get("app", ""), "Swampnet")
    if app_path and not Path(app_path).is_absolute():
        raise ValueError("swampnet.app must be an absolute path")
    return {"app": app_path} if app_path else None


def resolve_swampnet_app(swampnet: dict | None) -> str | None:
    app_path = (swampnet or {}).get("app") or ""
    return app_path if app_path and Path(app_path).is_file() else None


def open_swampnet_app(swampnet: dict | None, open_path=None) -> str:
    """Start Swampnet on this PC, or bring its window up if it is already running (Swampnet.bat does both)."""
    launcher = open_path or getattr(os, "startfile", None)
    if launcher is None:
        raise RuntimeError("Launching apps directly is only supported on Windows")
    app_path = resolve_swampnet_app(swampnet)
    if not app_path:
        raise FileNotFoundError(f"Swampnet not found: {(swampnet or {}).get('app') or 'swampnet.app is not set'}")
    launcher(app_path)  # noqa: S606 - user-configured local app
    return app_path


GOOSE_PROVIDER_ID = "custom_launchpad"
GOOSE_IDLE_CONTEXT = 65536
_GOOSE_YAML_KEY = re.compile(r"^(GOOSE_[A-Z_]+)[ \t]*:[ \t]*(.*?)[ \t]*$")


def load_goose_settings(raw) -> dict | None:
    """Optional Goose integration: keeps a Launchpad provider and the live context limit in Goose's config,
    and/or opens Goose desktop from the tray and the launcher page. Off unless config.json sets it."""
    if raw in (None, {}):
        return None
    if not isinstance(raw, dict):
        raise ValueError("goose config must be a JSON object")
    config_dir = normalize_optional_path(raw.get("config_dir", ""), "Goose config folder")
    app_path = normalize_optional_path(raw.get("app", ""), "Goose desktop app")
    sync_flag = bool(raw.get("sync", False))
    if config_dir and not Path(config_dir).is_absolute():
        raise ValueError("goose.config_dir must be an absolute path")
    if app_path and not Path(app_path).is_absolute():
        raise ValueError("goose.app must be an absolute path")
    if sync_flag and not config_dir:
        raise ValueError("goose.config_dir is required when Goose sync is enabled")
    if not sync_flag and not app_path:
        return None
    return {"config_dir": config_dir, "app": app_path, "sync": sync_flag}


def _write_text_atomic(path: Path, text: str, newline: str = "\n") -> None:
    temp_path = path.with_name(path.name + ".launchpad.tmp")
    with temp_path.open("w", encoding="utf-8", newline=newline) as handle:
        handle.write(text)
    os.replace(temp_path, path)


def _goose_yaml_scalar(value: str) -> str:
    value = value.split(" #", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value


def _set_goose_context_limit(config_yaml: Path, context: int | None) -> bool:
    """Set (or, with None, remove) top-level GOOSE_CONTEXT_LIMIT, only while Goose uses Launchpad's provider.

    Goose re-reads config.yaml on every context-limit lookup, so this takes effect without a Goose restart.
    Only top-level `GOOSE_*: value` lines are touched; everything else Goose wrote is kept byte for byte.
    """
    if not config_yaml.is_file():
        return False
    with config_yaml.open("r", encoding="utf-8", newline="") as handle:
        original = handle.read()
    newline = "\r\n" if "\r\n" in original else "\n"
    lines = original.splitlines(keepends=True)
    provider = None
    limit_index = None
    for index, line in enumerate(lines):
        match = _GOOSE_YAML_KEY.match(line.rstrip("\r\n"))
        if not match:
            continue
        if match.group(1) == "GOOSE_PROVIDER":
            provider = _goose_yaml_scalar(match.group(2))
        elif match.group(1) == "GOOSE_CONTEXT_LIMIT":
            limit_index = index
    if provider != GOOSE_PROVIDER_ID:
        return False
    if context is None:
        if limit_index is None:
            return False
        del lines[limit_index]
    else:
        new_line = f"GOOSE_CONTEXT_LIMIT: {int(context)}{newline}"
        if limit_index is None:
            if lines and not lines[-1].endswith(("\n", "\r")):
                lines[-1] += newline
            lines.insert(0, new_line)
        elif lines[limit_index].rstrip("\r\n") == new_line.rstrip("\r\n"):
            return False
        else:
            lines[limit_index] = new_line
    _write_text_atomic(config_yaml, "".join(lines), newline="")
    return True


def sync_goose_config(
    goose: dict | None,
    server_port: int,
    *,
    active_context: int | None = None,
) -> bool:
    """Write Goose's `custom_launchpad` provider and keep GOOSE_CONTEXT_LIMIT on the running profile's context."""
    if not goose or not goose.get("sync"):
        return False
    config_dir = Path(goose["config_dir"])
    if not config_dir.is_dir():
        LOGGER.warning("Goose config folder not found, skipping sync: %s", config_dir)
        return False
    context = int(active_context) if active_context else None
    changed = False
    providers_dir = config_dir / "custom_providers"
    providers_dir.mkdir(exist_ok=True)
    provider_path = providers_dir / f"{GOOSE_PROVIDER_ID}.json"
    existing = None
    if provider_path.is_file():
        try:
            existing = json.loads(provider_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
    provider_context = context
    if provider_context is None:
        try:
            provider_context = int(existing["models"][0]["context_limit"])
        except (TypeError, KeyError, IndexError, ValueError):
            provider_context = GOOSE_IDLE_CONTEXT
    provider = {
        "name": GOOSE_PROVIDER_ID,
        "engine": "openai",
        "display_name": "Local Model Launchpad",
        "description": f"Whatever model Local Model Launchpad is running on port {server_port} (llama.cpp or Strata)",
        "api_key_env": "",
        "base_url": f"http://127.0.0.1:{server_port}/v1/chat/completions",
        "models": [{"name": "current", "context_limit": provider_context}],
        "headers": None,
        "timeout_seconds": 3600,
        "supports_streaming": True,
        "requires_auth": False,
        "dynamic_models": False,
    }
    if existing != provider:
        _write_text_atomic(provider_path, json.dumps(provider, indent=2) + "\n")
        changed = True
    if context is not None and _set_goose_context_limit(config_dir / "config.yaml", context):
        changed = True
    if changed:
        LOGGER.info("Synced Goose provider '%s' (context %s): %s", GOOSE_PROVIDER_ID, provider_context, config_dir)
    return changed


def load_user_settings(default_executable: str, default_opencode: dict | None = None) -> dict:
    default_opencode = default_opencode or {}
    if SETTINGS_PATH.is_file():
        with SETTINGS_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("settings.json must contain a JSON object")
    else:
        data = {
            "openwebui_enabled": False,
            "openwebui_root": str(DEFAULT_OPENWEBUI_ROOT),
            "openwebui_url": "http://127.0.0.1:8181",
            "openterminal_url": "http://127.0.0.1:8765",
            "librechat_root": str(DEFAULT_LIBRECHAT_ROOT),
            "librechat_url": "http://127.0.0.1:3080",
            "vane_enabled": False,
            "vane_url": "http://127.0.0.1:32761",
            "llama_server_executable": default_executable,
            "llama_mayhem": False,
            "opencode_sync": bool(default_opencode.get("sync", False)),
            "opencode_config_path": str(default_opencode.get("config_path", "")),
            "opencode_app_path": str(default_opencode.get("app", "")),
        }
    openwebui_enabled = data.get("openwebui_enabled", False)
    if not isinstance(openwebui_enabled, bool):
        raise ValueError("openwebui_enabled must be true or false")
    vane_enabled = data.get("vane_enabled", False)
    if not isinstance(vane_enabled, bool):
        raise ValueError("vane_enabled must be true or false")
    llama_mayhem = data.get("llama_mayhem", False)
    if not isinstance(llama_mayhem, bool):
        raise ValueError("llama_mayhem must be true or false")
    opencode_sync = data.get("opencode_sync", bool(default_opencode.get("sync", False)))
    if not isinstance(opencode_sync, bool):
        raise ValueError("opencode_sync must be true or false")
    opencode_config_path = normalize_optional_path(
        data.get("opencode_config_path", default_opencode.get("config_path", "")),
        "OpenCode config",
    )
    opencode_app_path = normalize_optional_path(
        data.get("opencode_app_path", default_opencode.get("app", "")),
        "OpenCode desktop app",
    )
    return {
        "openwebui_enabled": openwebui_enabled,
        "openwebui_root": normalize_service_root(data.get("openwebui_root", str(DEFAULT_OPENWEBUI_ROOT)), "OpenWebUI"),
        "openwebui_url": normalize_service_url(data.get("openwebui_url", "http://127.0.0.1:8181"), "OpenWebUI"),
        "openterminal_url": normalize_service_url(data.get("openterminal_url", "http://127.0.0.1:8765"), "OpenTerminal"),
        "librechat_root": normalize_service_root(data.get("librechat_root", str(DEFAULT_LIBRECHAT_ROOT)), "LibreChat"),
        "librechat_url": normalize_service_url(data.get("librechat_url", "http://127.0.0.1:3080"), "LibreChat"),
        "vane_enabled": vane_enabled,
        "vane_url": normalize_service_url(data.get("vane_url", "http://127.0.0.1:32761"), "Vane"),
        "llama_server_executable": validate_server_executable(data.get("llama_server_executable")),
        "llama_mayhem": llama_mayhem,
        "opencode_sync": opencode_sync,
        "opencode_config_path": opencode_config_path,
        "opencode_app_path": opencode_app_path,
    }


def persist_user_settings(settings: dict) -> None:
    SETTINGS_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if SETTINGS_PATH.is_file():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        shutil.copy2(SETTINGS_PATH, SETTINGS_BACKUP_DIR / f"settings-{stamp}.json")
    temp_path = SETTINGS_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(settings, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, SETTINGS_PATH)


BUILTIN_SERVICE_IDS = frozenset({"openwebui", "openterminal", "librechat", "vane"})
CUSTOM_SERVICE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,47}$"


def normalize_custom_service_url(raw_value, label: str) -> str:
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"{label} URL is required")
    value = raw_value.strip()
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"{label} must be an http:// or https:// URL without credentials")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError(f"{label} port must be from 1 to 65535")
    return value


def load_custom_services(raw_services) -> dict[str, dict]:
    if raw_services is None:
        return {}
    if not isinstance(raw_services, list):
        raise ValueError("custom_services must be a list of service objects")
    parsed: dict[str, dict] = {}
    for index, raw in enumerate(raw_services):
        if not isinstance(raw, dict):
            raise ValueError(f"custom_services[{index}] must be an object")
        service_id = str(raw.get("id") or "").strip().lower()
        if not re.fullmatch(CUSTOM_SERVICE_ID_PATTERN, service_id):
            raise ValueError(f"custom_services[{index}].id must be a lowercase slug (a-z, 0-9, -, _)")
        if service_id in BUILTIN_SERVICE_IDS or service_id in parsed:
            raise ValueError(f"custom_services[{index}].id conflicts with an existing service: {service_id}")
        name = str(raw.get("name") or "").strip()
        if not name or len(name) > 60:
            raise ValueError(f"custom_services.{service_id}.name is required and must be at most 60 characters")
        group = str(raw.get("group") or name).strip()
        if not group or len(group) > 60:
            raise ValueError(f"custom_services.{service_id}.group must be at most 60 characters")
        row_label = str(raw.get("row_label") or name).strip()
        if not row_label or len(row_label) > 60:
            raise ValueError(f"custom_services.{service_id}.row_label must be at most 60 characters")
        health_url = normalize_custom_service_url(raw.get("health_url"), f"custom_services.{service_id}.health_url")
        raw_open = raw.get("open_url")
        open_url = normalize_custom_service_url(raw_open, f"custom_services.{service_id}.open_url") if raw_open else None
        spec: dict = {
            "name": name,
            "group": group,
            "row_label": row_label,
            "health_url": health_url,
            "open_url": open_url,
            "custom": True,
        }
        raw_port = raw.get("port")
        if raw_port not in (None, ""):
            if isinstance(raw_port, bool) or not isinstance(raw_port, int) or not 1 <= raw_port <= 65535:
                raise ValueError(f"custom_services.{service_id}.port must be an integer from 1 to 65535")
            spec["port"] = raw_port
        raw_script = raw.get("script")
        if raw_script not in (None, ""):
            script_path = Path(str(raw_script).strip())
            if not script_path.is_absolute():
                raise ValueError(f"custom_services.{service_id}.script must be an absolute path")
            spec["script"] = script_path
            raw_cwd = raw.get("working_directory")
            if raw_cwd not in (None, ""):
                cwd_path = Path(str(raw_cwd).strip())
                if not cwd_path.is_absolute():
                    raise ValueError(f"custom_services.{service_id}.working_directory must be an absolute path")
                spec["working_directory"] = cwd_path
            else:
                spec["working_directory"] = script_path.parent
            if "port" not in spec:
                inferred_port = urlparse(health_url).port
                if not inferred_port:
                    raise ValueError(f"custom_services.{service_id}.port is required when script is set")
                spec["port"] = int(inferred_port)
            raw_stdout = raw.get("stdout")
            raw_stderr = raw.get("stderr")
            spec["stdout"] = Path(str(raw_stdout).strip()) if raw_stdout else (LOG_DIR / f"{service_id}.out.log")
            spec["stderr"] = Path(str(raw_stderr).strip()) if raw_stderr else (LOG_DIR / f"{service_id}.err.log")
        parsed[service_id] = spec
    return parsed


def service_definitions(config: dict) -> dict[str, dict]:
    openwebui_root = Path(config.get("openwebui_root", str(DEFAULT_OPENWEBUI_ROOT))).resolve()
    openterminal_root = openwebui_root / "OpenTerminal"
    librechat_root = Path(config.get("librechat_root", str(DEFAULT_LIBRECHAT_ROOT))).resolve()
    terminal_config_path = openterminal_root / "config.toml"
    terminal_config = {}
    if terminal_config_path.is_file():
        try:
            with terminal_config_path.open("rb") as handle:
                terminal_config = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError):
            LOGGER.warning("Unable to read optional OpenTerminal config: %s", terminal_config_path)
    terminal_port = int(terminal_config.get("port", 8765))
    openwebui_port = int(urlparse(config["openwebui_url"]).port or 8181)
    librechat_port = int(urlparse(config["librechat_url"]).port or 3080)
    terminal_endpoint = config["openterminal_url"].rstrip("/")
    definitions = {
        "openwebui": {
            "name": "OpenWebUI",
            "script": openwebui_root / "Start-OpenWebUI.ps1",
            "working_directory": openwebui_root,
            "port": openwebui_port,
            "health_url": config["openwebui_url"],
            "open_url": config["openwebui_url"],
            "stdout": openwebui_root / "logs" / "open-webui.out.log",
            "stderr": openwebui_root / "logs" / "open-webui.err.log",
        },
        "openterminal": {
            "name": "OpenTerminal",
            "script": openterminal_root / "Start-OpenTerminal.ps1",
            "working_directory": openterminal_root,
            "port": terminal_port,
            "health_url": f"{terminal_endpoint}/health",
            "open_url": None,
            "stdout": openterminal_root / "logs" / "open-terminal.out.log",
            "stderr": openterminal_root / "logs" / "open-terminal.err.log",
        },
        "librechat": {
            "name": "LibreChat",
            "script": librechat_root / "Start-LibreChat.ps1",
            "working_directory": librechat_root,
            "port": librechat_port,
            "health_url": config["librechat_url"],
            "open_url": config["librechat_url"],
            "stdout": librechat_root / "logs" / "librechat-launchpad.out.log",
            "stderr": librechat_root / "logs" / "librechat-launchpad.err.log",
        },
        "vane": {
            "name": "Vane",
            "health_url": config["vane_url"],
            "open_url": config["vane_url"],
        },
    }
    for service_id, spec in (config.get("_custom_services") or {}).items():
        definitions[service_id] = dict(spec)
    return definitions


def url_is_live(url: str, timeout: float = 1.5) -> bool:
    try:
        request = Request(url, headers={"User-Agent": "Local-Model-Launchpad/1.0"})
        with urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 500
    except Exception:
        return False


def load_managed_service_state() -> dict:
    if not MANAGED_SERVICES_PATH.is_file():
        return {"version": 1, "services": {}}
    try:
        with MANAGED_SERVICES_PATH.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if state.get("version") != 1 or not isinstance(state.get("services"), dict):
            raise ValueError("unsupported managed service state")
        return state
    except (OSError, ValueError, json.JSONDecodeError):
        LOGGER.warning("Ignoring invalid managed service state: %s", MANAGED_SERVICES_PATH)
        return {"version": 1, "services": {}}


def persist_managed_service_state(state: dict) -> None:
    temp_path = MANAGED_SERVICES_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, MANAGED_SERVICES_PATH)


def update_managed_service_record(service_id: str, record: dict | None) -> None:
    state = load_managed_service_state()
    if record is None:
        state["services"].pop(service_id, None)
    else:
        state["services"][service_id] = record
    if state["services"]:
        persist_managed_service_state(state)
    else:
        MANAGED_SERVICES_PATH.unlink(missing_ok=True)


def validated_managed_service_record(service_id: str, spec: dict) -> dict | None:
    record = load_managed_service_state()["services"].get(service_id)
    if not isinstance(record, dict):
        return None
    try:
        recorded_port = int(record.get("port", -1))
    except (TypeError, ValueError):
        return None
    if recorded_port != int(spec["port"]):
        return None
    listener = record.get("listener")
    if not isinstance(listener, dict):
        return None
    try:
        pid = int(listener["pid"])
    except (KeyError, TypeError, ValueError):
        return None
    if pid not in listener_pids(spec["port"]) or not process_identity_matches(pid, listener):
        return None
    return record


def registered_model_directory(registry) -> Path:
    with registry.lock:
        parents = [
            str(Path(model["model_path"]).resolve().parent)
            for model in registry.data.get("models", [])
            if isinstance(model.get("model_path"), str) and model["model_path"]
        ]
    if parents:
        try:
            common = Path(os.path.commonpath(parents))
            if common.is_dir():
                return common
        except (OSError, ValueError):
            pass
    return Path.home()


def choose_gguf_file(initial_path: str, default_directory: Path, title: str) -> str | None:
    if os.name != "nt":
        raise RuntimeError("The native GGUF picker is available on Windows only")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("The Python installation does not include the Windows file picker") from exc

    initial_directory = default_directory
    initial_file = ""
    if initial_path:
        candidate = Path(initial_path).expanduser()
        if candidate.is_dir():
            initial_directory = candidate
        elif candidate.is_file():
            initial_directory = candidate.parent
            initial_file = candidate.name
        elif candidate.parent.is_dir():
            initial_directory = candidate.parent
            initial_file = candidate.name

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            parent=root,
            title=title,
            initialdir=str(initial_directory),
            initialfile=initial_file,
            filetypes=(("GGUF model files", "*.gguf"), ("All files", "*.*")),
        )
    except tk.TclError as exc:
        raise RuntimeError(f"Unable to open the Windows file picker: {exc}") from exc
    finally:
        if root is not None:
            root.destroy()

    if not selected:
        return None
    selected_path = Path(selected).resolve()
    if selected_path.suffix.casefold() != ".gguf" or not selected_path.is_file():
        raise ValueError("Choose an existing .gguf file")
    return str(selected_path)


def choose_directory(initial_path: str, default_directory: Path, title: str) -> str | None:
    if os.name != "nt":
        raise RuntimeError("The native folder picker is available on Windows only")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("The Python installation does not include the Windows folder picker") from exc

    initial_directory = default_directory
    if initial_path:
        candidate = Path(initial_path).expanduser()
        if candidate.is_dir():
            initial_directory = candidate
        elif candidate.parent.is_dir():
            initial_directory = candidate.parent

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            parent=root,
            title=title,
            initialdir=str(initial_directory),
        )
    except tk.TclError as exc:
        raise RuntimeError(f"Unable to open the Windows folder picker: {exc}") from exc
    finally:
        if root is not None:
            root.destroy()

    if not selected:
        return None
    selected_path = Path(selected).resolve()
    if not selected_path.is_dir():
        raise ValueError("Choose an existing folder")
    return str(selected_path)


def save_strata_control_dir(config: dict, raw_control_dir: str) -> dict:
    """Validate and atomically persist `strata.control_dir` in config.json without disturbing other keys."""
    control = setup_wizard.validate_strata_control_dir(raw_control_dir)
    if CONFIG_PATH.is_file():
        disk_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(disk_cfg, dict):
            raise ValueError("config.json must contain a JSON object")
    else:
        disk_cfg = {}
    strata_cfg = dict(disk_cfg.get("strata") or {}) if isinstance(disk_cfg.get("strata"), dict) else {}
    strata_cfg["control_dir"] = str(control)
    strata_cfg.setdefault("outside_port", int((config.get("strata") or {}).get("outside_port", 8091)))
    disk_cfg["strata"] = strata_cfg
    if CONFIG_PATH.is_file():
        temp_path = CONFIG_PATH.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(disk_cfg, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, CONFIG_PATH)
    config["strata"] = dict(strata_cfg)
    LOGGER.info("Saved Strata control_dir=%s", control)
    return setup_wizard.detect_strata_install(str(control))


def normalized_ip_address(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        address = ipaddress.ip_address(value.split("%", 1)[0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
    except ValueError:
        return None
    return address


def is_local_machine_address(value: str, connection_local_address: str = "") -> bool:
    address = normalized_ip_address(value)
    if address is None:
        return False
    if address.is_loopback:
        return True

    # A browser using one of this host's own LAN addresses produces an accepted
    # connection with the same normalized address at both endpoints. Comparing
    # the live connection is reliable even when hostname resolution temporarily
    # omits an active interface on a multi-adapter Windows host.
    local_endpoint = normalized_ip_address(connection_local_address)
    if local_endpoint is not None and address == local_endpoint:
        return True

    local_addresses = set()
    for hostname in {socket.gethostname(), socket.getfqdn()}:
        try:
            for info in socket.getaddrinfo(hostname, None):
                candidate = normalized_ip_address(info[4][0])
                if candidate is not None:
                    local_addresses.add(candidate)
        except OSError:
            continue
    return address in local_addresses


def service_status(config: dict, *, timeout: float = 1.5, parallel: bool = False) -> dict:
    llama_mayhem = bool(config.get("llama_mayhem", False))
    definitions = service_definitions(config)

    def probe(item: tuple[str, dict]) -> tuple[str, dict]:
        service_id, spec = item
        managed = False
        listening = False
        if "port" in spec:
            listening = bool(listener_pids(spec["port"]))
            managed = validated_managed_service_record(service_id, spec) is not None
        live = url_is_live(spec["health_url"], timeout=timeout)
        return service_id, {
            "id": service_id,
            "name": spec["name"],
            "custom": bool(spec.get("custom", False)),
            "group": spec.get("group", ""),
            "row_label": spec.get("row_label", spec["name"]),
            "live": live,
            "open_url": spec["open_url"],
            "managed": managed,
            "can_start": "script" in spec and not listening,
            "can_stop": managed or (llama_mayhem and listening and "script" in spec),
            "can_restart": managed or (llama_mayhem and listening and "script" in spec),
            "control_note": (
                "Llama Mayhem can forcibly stop any process listening on this port"
                if llama_mayhem and listening and "script" in spec
                else "Managed by this Launchpad installation"
                if managed
                else "Connected externally; stop it manually once to hand control to Launchpad"
                if live and "script" in spec
                else "Status only"
                if "script" not in spec
                else "Ready to start"
            ),
        }

    if not parallel or len(definitions) <= 1:
        return dict(probe(item) for item in definitions.items())
    with ThreadPoolExecutor(max_workers=len(definitions)) as pool:
        return dict(pool.map(probe, definitions.items()))


def fast_tray_service_status(config: dict) -> list[dict]:
    """Probe connected services quickly in parallel while preserving public ownership flags."""
    probed = service_status(config, timeout=0.25, parallel=True)
    items: list[dict] = []
    for entry in probed.values():
        item = dict(entry)
        item["controllable"] = bool(item.get("can_start") or item.get("can_stop") or item.get("can_restart"))
        items.append(item)
    return items


def copy_text_to_clipboard(text: str) -> bool:
    """Copy plain Unicode text to the Windows clipboard."""
    if os.name != "nt":
        return False
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = (wintypes.UINT, ctypes.c_size_t)
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    kernel32.GlobalFree.argtypes = (ctypes.c_void_p,)
    kernel32.GlobalFree.restype = ctypes.c_void_p
    user32.OpenClipboard.argtypes = (wintypes.HWND,)
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = ()
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.SetClipboardData.argtypes = (wintypes.UINT, ctypes.c_void_p)
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.CloseClipboard.argtypes = ()
    user32.CloseClipboard.restype = wintypes.BOOL

    data = text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-16-le") + b"\x00\x00"
    opened = False
    for _ in range(3):
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.02)
    if not opened:
        return False
    hmem = None
    try:
        user32.EmptyClipboard()
        hmem = kernel32.GlobalAlloc(0x0002, len(data))
        if not hmem:
            return False
        ptr = kernel32.GlobalLock(hmem)
        if not ptr:
            return False
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            kernel32.GlobalUnlock(hmem)
        if not user32.SetClipboardData(13, hmem):
            return False
        hmem = None
        return True
    finally:
        if hmem is not None:
            kernel32.GlobalFree(hmem)
        user32.CloseClipboard()


def system_resources() -> dict:
    ram = None
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = (
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            )

        memory = MEMORYSTATUSEX()
        memory.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        kernel32 = ctypes.windll.kernel32
        kernel32.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(MEMORYSTATUSEX),)
        kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            ram = {
                "used_mib": round((memory.ullTotalPhys - memory.ullAvailPhys) / 1_048_576),
                "total_mib": round(memory.ullTotalPhys / 1_048_576),
                "percent": int(memory.dwMemoryLoad),
            }

    vram = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            completed = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            values = []
            gpus = []
            for line in completed.stdout.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 3:
                    used_i, total_i = int(parts[1]), int(parts[2])
                    values.append((used_i, total_i))
                    gpus.append({"name": parts[0], "used_mib": used_i, "total_mib": total_i})
                elif len(parts) == 2:
                    used_i, total_i = int(parts[0]), int(parts[1])
                    values.append((used_i, total_i))
                    gpus.append({"name": "NVIDIA GPU", "used_mib": used_i, "total_mib": total_i})
            if values:
                used = sum(item[0] for item in values)
                total = sum(item[1] for item in values)
                vram = {
                    "used_mib": used,
                    "total_mib": total,
                    "percent": round(used * 100 / total) if total else 0,
                    "gpu_count": len(values),
                    "gpus": gpus,
                }
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {"ram": ram, "vram": vram, "updated_at": utc_now()}


_SERVER_DEVICES_CACHE: dict[tuple[str, float], list[tuple[str, str]]] = {}
_SERVER_HELP_CACHE: dict[tuple[str, float], str] = {}


def cpu_processor_name() -> str:
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return re.sub(r"\s+", " ", value).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def parse_device_list(output: str) -> list[tuple[str, str]]:
    devices: list[tuple[str, str]] = []
    in_section = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("available devices"):
            in_section = True
            continue
        if not in_section:
            continue
        match = re.match(r"^([^:\s]+)\s*:\s*(.+)$", line)
        if match:
            devices.append((match.group(1), match.group(2).strip()))
    return devices


def detect_server_devices(executable: str) -> list[tuple[str, str]]:
    exe_path = Path(executable)
    if not exe_path.is_file():
        return []
    try:
        cache_key = (str(exe_path), exe_path.stat().st_mtime)
    except OSError:
        return []
    cached = _SERVER_DEVICES_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    try:
        completed = subprocess.run(
            [str(exe_path), "--list-devices"],
            cwd=str(exe_path.parent),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    devices = parse_device_list(f"{completed.stdout}\n{completed.stderr}")
    _SERVER_DEVICES_CACHE[cache_key] = devices
    return list(devices)


def server_help_text(executable: str) -> str:
    """Return and cache `llama-server --help` output for build capability detection."""
    exe_path = Path(executable)
    if not exe_path.is_file():
        return ""
    try:
        cache_key = (str(exe_path), exe_path.stat().st_mtime)
    except OSError:
        return ""
    cached = _SERVER_HELP_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        completed = subprocess.run(
            [str(exe_path), "--help"],
            cwd=str(exe_path.parent),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        help_text = f"{completed.stdout}\n{completed.stderr}"
    except (OSError, subprocess.SubprocessError):
        help_text = ""
    _SERVER_HELP_CACHE[cache_key] = help_text
    return help_text


def no_mmap_args(executable: str) -> list[str]:
    """Use `--load-mode none` on llama.cpp v1.0+ builds that removed `--no-mmap`."""
    help_text = server_help_text(executable)
    if "--load-mode" in help_text and "--no-mmap" not in help_text:
        return ["--load-mode", "none"]
    return ["--no-mmap"]


def detect_hardware_profile(executable: str | None = None) -> dict:
    resources = system_resources()
    ram = resources.get("ram")
    vram = resources.get("vram")
    devices = detect_server_devices(executable) if executable else []
    gpus = list((vram or {}).get("gpus") or [])
    vram_total_mib = vram.get("total_mib") if vram else None
    vram_free_mib = max(0, vram["total_mib"] - vram["used_mib"]) if vram else None
    if vram_total_mib is None and devices:
        parsed_totals = []
        for device_id, desc in devices:
            mem_match = re.search(r"\((\d+)\s*MiB", desc, re.IGNORECASE)
            free_match = re.search(r",\s*(\d+)\s*MiB\s*free", desc, re.IGNORECASE)
            if mem_match:
                total_i = int(mem_match.group(1))
                free_i = int(free_match.group(1)) if free_match else total_i
                parsed_totals.append((total_i, free_i))
                gpus.append({"name": f"{device_id}: {desc.split('(')[0].strip()}", "total_mib": total_i, "used_mib": max(0, total_i - free_i)})
        if parsed_totals:
            vram_total_mib = sum(x[0] for x in parsed_totals)
            vram_free_mib = sum(x[1] for x in parsed_totals)
    help_text = server_help_text(executable) if executable else ""
    version_text = ""
    if executable and Path(executable).is_file():
        try:
            res = subprocess.run(
                [executable, "--version"],
                cwd=str(Path(executable).parent),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            lines = [line.strip() for line in f"{res.stdout}\n{res.stderr}".splitlines() if line.strip()]
            version_text = next((line for line in lines if "version:" in line.lower()), lines[0] if lines else "")
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "cpu": cpu_processor_name(),
        "ram_total_mib": ram["total_mib"] if ram else None,
        "ram_avail_mib": max(0, ram["total_mib"] - ram["used_mib"]) if ram else None,
        "vram_total_mib": vram_total_mib,
        "vram_free_mib": vram_free_mib,
        "gpus": gpus,
        "devices": [{"id": d_id, "description": desc} for d_id, desc in devices],
        "runtime": {
            "executable": executable or "",
            "version": version_text,
            "supports_load_mode": "--load-mode" in help_text,
            "supports_ple": "--ple" in help_text or "--shard" in help_text,
            "supports_draft_mtp": "draft-mtp" in help_text,
        },
    }


QUANT_TIERS = (
    {"quant": "Q8_0", "bpp": 8.5, "quality": "Near-lossless", "runtime": "stock"},
    {"quant": "Q6_K", "bpp": 6.6, "quality": "Very high", "runtime": "stock"},
    {"quant": "Q5_K_M", "bpp": 5.7, "quality": "High", "runtime": "stock"},
    {"quant": "Q4_K_M / UD-Q4_K_XL", "bpp": 4.85, "quality": "Sweet spot", "runtime": "stock"},
    {"quant": "IQ4_XS", "bpp": 4.35, "quality": "Compact 4-bit", "runtime": "stock"},
    {"quant": "IQ3_S", "bpp": 3.6, "quality": "Solid 3-bit", "runtime": "stock"},
    {"quant": "IQ3_XXS", "bpp": 3.3, "quality": "Aggressive 3-bit (great for GSQ-RCO)", "runtime": "stock"},
    {"quant": "Q2_K_XL", "bpp": 3.05, "quality": "Compact 2/3-bit", "runtime": "stock"},
    {"quant": "IQ2_S", "bpp": 2.75, "quality": "Smallest non-ternary", "runtime": "stock"},
    {"quant": "PTQ1_0 (Ternary)", "bpp": 1.65, "quality": "1-bit ternary (needs PrismML fork)", "runtime": "prismml"},
)


def recommend_quants_for_system(
    vram_mib: int | None,
    ram_mib: int | None,
    *,
    params_b: float = 9.0,
    active_params_b: float | None = None,
    context_tokens: int = 32768,
) -> dict:
    """Estimate quant fit and starter picks for the user's VRAM + RAM."""
    params_b = max(0.5, min(float(params_b), 1000.0))
    is_moe = active_params_b is not None and 0 < float(active_params_b) < params_b * 0.6
    context_tokens = max(512, min(int(context_tokens), 1_048_576))
    vram_gib = (vram_mib or 0) / 1024.0
    ram_gib = (ram_mib or 0) / 1024.0
    vram_budget = max(0.0, vram_gib - 0.85) if vram_mib else 0.0
    ram_budget = max(0.0, ram_gib - 4.5) if ram_mib else 0.0
    total_budget = vram_budget + ram_budget
    kv_gib_per_32k = (0.75 if is_moe else max(0.6, min(4.0, params_b * 0.085)))
    kv_gib = kv_gib_per_32k * (context_tokens / 32768.0)

    evaluations: list[dict] = []
    best_pick = None
    runner_up = None
    for tier in QUANT_TIERS:
        weights_gib = params_b * (tier["bpp"] / 8.0) * 1.04
        needed_total = weights_gib + kv_gib
        if vram_budget > 0 and needed_total <= vram_budget:
            placement = "full_gpu"
            placement_label = "Full GPU (fastest)"
            speed_note = "All weights + context fit in VRAM"
        elif is_moe and vram_budget >= 3.5 and needed_total <= total_budget:
            if needed_total <= total_budget * 0.78:
                placement = "moe_offload"
                placement_label = "GPU + RAM MoE offload"
                speed_note = "Attention + KV in VRAM, routed experts in RAM (use batch/ubatch 2048)"
            else:
                placement = "moe_offload_tight"
                placement_label = "GPU + RAM MoE offload (tight)"
                speed_note = "Saturates most available RAM; choose Q4/IQ4/IQ3_XXS for safer OS headroom"
        elif vram_budget > 0 and needed_total <= total_budget:
            placement = "cpu_spill"
            placement_label = "Partial CPU/RAM spill (slow)"
            speed_note = "Dense weights exceed VRAM; decode slows down significantly"
        elif needed_total <= ram_budget:
            placement = "cpu_only"
            placement_label = "System RAM / CPU only"
            speed_note = "Runs on CPU RAM without GPU offload"
        else:
            placement = "too_large"
            placement_label = "Exceeds VRAM + RAM"
            speed_note = "Too large for available memory"
        entry = {
            "quant": tier["quant"],
            "quality": tier["quality"],
            "runtime": tier["runtime"],
            "estimated_weights_gib": round(weights_gib, 1),
            "estimated_total_gib": round(needed_total, 1),
            "placement": placement,
            "placement_label": placement_label,
            "speed_note": speed_note,
        }
        evaluations.append(entry)
        if tier["runtime"] == "stock" and placement in {"full_gpu", "moe_offload"}:
            if best_pick is None:
                best_pick = entry
            elif runner_up is None:
                runner_up = entry
    if best_pick is None or runner_up is None:
        for allowed in ("moe_offload_tight", "cpu_spill", "cpu_only"):
            for entry in evaluations:
                if entry["runtime"] == "stock" and entry["placement"] == allowed:
                    if best_pick is None:
                        best_pick = entry
                    elif runner_up is None and entry is not best_pick:
                        runner_up = entry
                        break
            if best_pick is not None and runner_up is not None:
                break

    picks_report = setup_wizard.recommend_hardware_picks(
        vram_mib,
        ram_mib,
        has_nvidia=None,
        disk_free_gib=setup_wizard.detect_disk_space(APP_DIR).get("free_gib"),
    )
    tier_name = picks_report["tier"]
    starter_picks = picks_report["starter_picks"]

    tips = [
        "Dense models perform best when 100% of layers and KV cache stay inside VRAM (<= 85-90% of total VRAM).",
        "MoE models with small active parameters (like Qwen 4 35B-A3B) offload well to system RAM: on llama.cpp keep --fit on and raise batch/ubatch to 2048/2048; on NVIDIA GPUs, optional Strata with MTP runs 3-4x faster.",
        "For Qwen 4 GSQ-RCO quants, keep the n-gram (--ple) table on an NVMe/SATA SSD (~57 GB for llama.cpp, ~75 GB with Strata prepared files) so it memory-maps fast without filling RAM.",
        "PTQ1_0 / PQ2_0 ternary models require the PrismML llama.cpp fork registered under server.builds in config.json.",
    ]
    return {
        "tier": tier_name,
        "vram_gib": round(vram_gib, 1),
        "ram_gib": round(ram_gib, 1),
        "vram_budget_gib": round(vram_budget, 1),
        "ram_budget_gib": round(ram_budget, 1),
        "estimated_kv_gib": round(kv_gib, 2),
        "disk_free_gib": picks_report.get("disk_free_gib"),
        "disk_warning": picks_report.get("disk_warning"),
        "primary_pick": picks_report.get("primary_pick"),
        "best_pick": best_pick,
        "runner_up": runner_up,
        "evaluations": evaluations,
        "starter_picks": starter_picks,
        "tips": tips,
    }


def sourcing_guide_payload() -> dict:
    return setup_wizard.sourcing_guide_data()


def _read_gguf_header_summary(path: Path) -> dict:
    summary = {
        "architecture": None,
        "context_length": None,
        "split_count": 1,
        "has_mtp": False,
        "has_ple": False,
        "identity": {"base_models": []},
    }
    identity_keys = {"general.name", "general.basename", "general.finetune", "general.size_label"}
    try:
        with path.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                return summary
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", handle.read(20))
            scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            scalar_fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}

            def read_str() -> str:
                n = struct.unpack("<Q", handle.read(8))[0]
                if n > 1_048_576:
                    handle.seek(n, os.SEEK_CUR)
                    return ""
                return handle.read(n).decode("utf-8", errors="replace")

            def read_or_skip(vtype: int, keep: bool):
                if vtype in scalar_sizes:
                    raw = handle.read(scalar_sizes[vtype])
                    return struct.unpack(scalar_fmts[vtype], raw)[0] if keep else None
                if vtype == 8:
                    return read_str() if keep else (handle.seek(struct.unpack("<Q", handle.read(8))[0], os.SEEK_CUR), None)[1]
                if vtype == 9:
                    atype, alen = struct.unpack("<IQ", handle.read(12))
                    if atype in scalar_sizes:
                        if keep and alen <= 8:
                            return [struct.unpack(scalar_fmts[atype], handle.read(scalar_sizes[atype]))[0] for _ in range(alen)]
                        handle.seek(scalar_sizes[atype] * alen, os.SEEK_CUR)
                    else:
                        for _ in range(alen):
                            read_or_skip(atype, False)
                    return None
                raise ValueError("Unsupported GGUF value type")

            for _ in range(min(n_kv, 256)):
                key = read_str()
                vtype = struct.unpack("<I", handle.read(4))[0]
                is_base_model_name = bool(re.fullmatch(r"general\.base_model\.\d+\.name", key))
                keep = (
                    key in {"general.architecture", "split.count"}
                    or key in identity_keys
                    or is_base_model_name
                    or key.endswith((".context_length", ".nextn_predict_layers", ".ple.layers"))
                )
                val = read_or_skip(vtype, keep)
                if key == "general.architecture" and isinstance(val, str):
                    summary["architecture"] = val
                elif key in identity_keys and isinstance(val, str) and val.strip():
                    summary["identity"][key] = val.strip()[:200]
                elif is_base_model_name and isinstance(val, str) and val.strip():
                    summary["identity"]["base_models"].append(val.strip()[:200])
                elif key == "split.count" and isinstance(val, int):
                    summary["split_count"] = val
                elif key.endswith(".context_length") and isinstance(val, int):
                    summary["context_length"] = val
                elif key.endswith(".nextn_predict_layers") and isinstance(val, int) and val > 0:
                    summary["has_mtp"] = True
                elif key.endswith(".ple.layers"):
                    summary["has_ple"] = True
            if not summary["has_mtp"] and n_tensors <= 2048:
                for _ in range(n_tensors):
                    tname = read_str()
                    nd = struct.unpack("<I", handle.read(4))[0]
                    handle.seek(8 * nd + 12, os.SEEK_CUR)
                    if ".nextn." in tname:
                        summary["has_mtp"] = True
                        break
    except (OSError, ValueError, struct.error):
        pass
    return summary


def inspect_gguf_target(model_path: str, mmproj_path: str = "", ple_path: str = "", hardware: dict | None = None) -> dict:
    validated_model = Path(ModelRegistry._validate_path(model_path, "Model path"))
    validated_mmproj = Path(ModelRegistry._validate_path(mmproj_path, "Projector path", required=False)) if mmproj_path else None
    validated_ple = Path(ModelRegistry._validate_path(ple_path, "N-gram / PLE shard path", required=False)) if ple_path else None

    header = _read_gguf_header_summary(validated_model)
    split_match = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", validated_model.name, re.IGNORECASE)
    found_shards = [validated_model]
    missing_shards: list[str] = []
    if split_match:
        prefix, _idx, total_str = split_match.groups()
        total_shards = max(int(total_str), header["split_count"])
        found_shards = []
        for idx in range(1, total_shards + 1):
            candidate = validated_model.with_name(f"{prefix}-{idx:05d}-of-{total_shards:05d}.gguf")
            if candidate.is_file():
                found_shards.append(candidate)
            else:
                missing_shards.append(candidate.name)
    total_model_bytes = sum(item.stat().st_size for item in found_shards)
    mmproj_bytes = validated_mmproj.stat().st_size if validated_mmproj else 0
    ple_bytes = validated_ple.stat().st_size if validated_ple else 0
    needs_ple = bool((header["has_ple"] or header["split_count"] > 1) and missing_shards and not validated_ple)

    vram_gib = ((hardware or {}).get("vram_total_mib") or 0) / 1024.0
    ram_gib = ((hardware or {}).get("ram_total_mib") or 0) / 1024.0
    core_gib = (total_model_bytes + mmproj_bytes) / (1024 ** 3)
    if vram_gib > 0 and core_gib <= max(0.0, vram_gib - 1.0):
        fit_status = "full_gpu"
        fit_message = f"Core weights ({core_gib:.1f} GiB) should fit in {vram_gib:.1f} GiB VRAM."
    elif vram_gib > 0 and ram_gib > 0 and core_gib <= max(0.0, vram_gib + ram_gib - 5.0):
        fit_status = "offload"
        fit_message = (
            f"Core weights ({core_gib:.1f} GiB) exceed {vram_gib:.1f} GiB VRAM and will offload to {ram_gib:.1f} GiB RAM "
            "(fast on small-active MoEs with batch/ubatch 2048; slow on dense models)."
        )
    elif ram_gib > 0 and core_gib <= max(0.0, ram_gib - 5.0):
        fit_status = "ram_only"
        fit_message = f"Core weights ({core_gib:.1f} GiB) fit only in system RAM ({ram_gib:.1f} GiB)."
    else:
        fit_status = "tight_or_large"
        fit_message = f"Core weights are {core_gib:.1f} GiB; verify memory headroom before loading."

    return {
        "model_path": str(validated_model),
        "total_model_bytes": total_model_bytes,
        "core_gib": round(core_gib, 2),
        "mmproj_bytes": mmproj_bytes,
        "ple_bytes": ple_bytes,
        "shard_count": max(header["split_count"], len(found_shards) + len(missing_shards)),
        "found_shards": [p.name for p in found_shards],
        "missing_shards": missing_shards,
        "needs_ple": needs_ple,
        "architecture": header["architecture"],
        "context_length": header["context_length"],
        "has_mtp": header["has_mtp"],
        "has_ple": header["has_ple"],
        "fit_status": fit_status,
        "fit_message": fit_message,
    }


def listener_pids(port: int) -> list[int]:
    completed = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"],
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    pattern = re.compile(rf":{port}\s+\S+\s+LISTENING\s+(\d+)\s*$", re.IGNORECASE)
    return sorted({int(match.group(1)) for line in completed.stdout.splitlines() if (match := pattern.search(line))})


def start_service(spec: dict) -> subprocess.Popen:
    if not POWERSHELL_EXE.is_file():
        raise FileNotFoundError(f"PowerShell not found: {POWERSHELL_EXE}")
    if not spec["script"].is_file():
        raise FileNotFoundError(f"Service launcher not found: {spec['script']}")
    spec["stdout"].parent.mkdir(parents=True, exist_ok=True)
    creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with spec["stdout"].open("ab", buffering=0) as stdout, spec["stderr"].open("ab", buffering=0) as stderr:
        return subprocess.Popen(
            [
                str(POWERSHELL_EXE),
                "-NoProfile",
                "-ExecutionPolicy", "Bypass",
                "-File", str(spec["script"]),
            ],
            cwd=str(spec["working_directory"]),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            creationflags=creation_flags,
        )


def wait_for_managed_service(service_id: str, spec: dict, launcher: subprocess.Popen, timeout: float = 30.0) -> dict:
    launcher_identity = process_identity(launcher.pid)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for pid in listener_pids(spec["port"]):
            listener_identity = process_identity(pid)
            if listener_identity:
                record = {
                    "service_id": service_id,
                    "port": int(spec["port"]),
                    "script": str(spec["script"]),
                    "listener": listener_identity,
                }
                if launcher_identity:
                    record["launcher"] = launcher_identity
                update_managed_service_record(service_id, record)
                return record
        return_code = launcher.poll()
        if return_code is not None:
            raise RuntimeError(f"{spec['name']} launcher exited with code {return_code} before opening port {spec['port']}")
        time.sleep(0.25)
    raise RuntimeError(f"{spec['name']} did not open port {spec['port']} within {timeout:g} seconds")


def stop_managed_service(service_id: str, spec: dict, record: dict) -> None:
    listener = record["listener"]
    listener_pid = int(listener["pid"])
    if listener_pid not in listener_pids(spec["port"]) or not process_identity_matches(listener_pid, listener):
        update_managed_service_record(service_id, None)
        raise RuntimeError(f"Refusing to stop {spec['name']} because its recorded process identity no longer matches")
    target = listener
    launcher = record.get("launcher")
    if isinstance(launcher, dict):
        try:
            launcher_pid = int(launcher["pid"])
        except (KeyError, TypeError, ValueError):
            launcher_pid = 0
        if launcher_pid and process_identity_matches(launcher_pid, launcher):
            target = launcher
    target_pid = int(target["pid"])
    def terminate_tree(pid: int) -> None:
        if os.name == "nt":
            result = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode not in {0, 128}:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"Unable to stop PID {pid}")
        else:
            os.kill(pid, 15)

    terminate_tree(target_pid)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and listener_pid in listener_pids(spec["port"]):
        time.sleep(0.2)
    if (
        target_pid != listener_pid
        and listener_pid in listener_pids(spec["port"])
        and process_identity_matches(listener_pid, listener)
    ):
        terminate_tree(listener_pid)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and listener_pid in listener_pids(spec["port"]):
            time.sleep(0.2)
    if listener_pid in listener_pids(spec["port"]):
        raise RuntimeError(f"{spec['name']} did not release port {spec['port']}")
    update_managed_service_record(service_id, None)


def stop_service_listeners(spec: dict) -> list[int]:
    pids = listener_pids(spec["port"])
    for pid in pids:
        if os.name == "nt":
            result = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode not in {0, 128}:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"Unable to stop PID {pid}")
        else:
            os.kill(pid, 15)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and listener_pids(spec["port"]):
        time.sleep(0.2)
    if listener_pids(spec["port"]):
        raise RuntimeError(f"{spec['name']} did not release port {spec['port']}")
    return pids


def control_service(config: dict, service_id: str, action: str) -> dict:
    if action not in {"start", "stop", "restart"}:
        raise ValueError("Service action must be start, stop, or restart")
    definitions = service_definitions(config)
    if service_id not in definitions or "script" not in definitions[service_id]:
        raise KeyError("Unknown service")
    spec = definitions[service_id]
    llama_mayhem = bool(config.get("llama_mayhem", False))
    record = validated_managed_service_record(service_id, spec)
    listening = bool(listener_pids(spec["port"]))
    if record is None and load_managed_service_state()["services"].get(service_id) is not None:
        update_managed_service_record(service_id, None)
    if action == "start" and listening:
        return service_status(config)[service_id]
    if action in {"stop", "restart"} and listening and llama_mayhem:
        stopped_pids = stop_service_listeners(spec)
        update_managed_service_record(service_id, None)
        LOGGER.warning(
            "Llama Mayhem action=%s service=%s terminated_listener_pids=%s",
            action,
            service_id,
            stopped_pids,
        )
        if action == "stop":
            return service_status(config)[service_id]
        record = None
        listening = False
    if action in {"stop", "restart"} and listening and record is None:
        raise RuntimeError(
            f"Refusing to {action} {spec['name']} because the listener was not started by this Launchpad installation"
        )
    if action == "stop":
        if record is None:
            raise RuntimeError(f"{spec['name']} is not running as a managed service")
        stop_managed_service(service_id, spec, record)
        LOGGER.info("Service action=stop service=%s pid=%s", service_id, record["listener"]["pid"])
        return service_status(config)[service_id]
    if action == "restart" and record is not None:
        stop_managed_service(service_id, spec, record)
    launcher = start_service(spec)
    record = wait_for_managed_service(service_id, spec, launcher)
    LOGGER.info("Service action=%s service=%s launcher=%s", action, service_id, spec["script"])
    return service_status(config)[service_id]


def configure_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("local-model-launchpad")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = RotatingFileHandler(
            LOG_DIR / "web-launcher.log",
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


LOGGER = configure_logging()


def normalize_options(value) -> dict:
    if value in (None, {}):
        return {}
    if not isinstance(value, dict):
        raise ValueError("Options must be a JSON object")
    unknown = set(value).difference(CUSTOM_OPTION_SPECS)
    if unknown:
        raise ValueError(f"Unknown options: {', '.join(sorted(unknown))}")

    normalized: dict[str, bool | int | float | str] = {}
    for name, raw_value in value.items():
        if raw_value is None:
            continue
        spec = CUSTOM_OPTION_SPECS[name]
        if spec["type"] == "gpu_layers":
            if raw_value == "auto":
                normalized[name] = raw_value
            elif isinstance(raw_value, int) and not isinstance(raw_value, bool) and 0 <= raw_value <= 1000:
                normalized[name] = raw_value
            else:
                raise ValueError("gpu_layers must be auto or a whole number between 0 and 1000")
            continue
        if spec["type"] is bool:
            if not isinstance(raw_value, bool):
                raise ValueError(f"{name} must be true or false")
            normalized[name] = raw_value
            continue
        if spec["type"] is str:
            if not isinstance(raw_value, str) or raw_value not in spec["choices"]:
                raise ValueError(f"{name} must be one of: {', '.join(spec['choices'])}")
            normalized[name] = raw_value
            continue
        if isinstance(raw_value, bool):
            raise ValueError(f"{name} must be numeric")
        if spec["type"] is int:
            if not isinstance(raw_value, int):
                raise ValueError(f"{name} must be a whole number")
            converted = raw_value
        else:
            if not isinstance(raw_value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            converted = float(raw_value)
            if not math.isfinite(converted):
                raise ValueError(f"{name} must be finite")
        if converted < spec["minimum"] or converted > spec["maximum"]:
            raise ValueError(f"{name} must be between {spec['minimum']} and {spec['maximum']}")
        normalized[name] = converted
    return normalized


def render_number(value: int | float) -> str:
    return str(value) if isinstance(value, int) else format(value, ".15g")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = {"host", "port", "allowed_networks", "models_file", "server", "environment"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing config keys: {', '.join(sorted(missing))}")

    server = config["server"]
    server_required = {
        "executable", "host", "port", "device", "gpu_layers", "fit", "flash_attention",
        "parallel", "batch_size", "ubatch_size", "timeout", "extra_args",
    }
    missing_server = server_required.difference(server)
    if missing_server:
        raise ValueError(f"Missing server config keys: {', '.join(sorted(missing_server))}")
    server["executable"] = validate_server_executable(server["executable"])
    if not isinstance(server["device"], str) or not server["device"].strip():
        raise ValueError("server.device must be 'auto', 'none', or a device reported by llama-server --list-devices")
    server["device"] = server["device"].strip()
    if not isinstance(server["extra_args"], list) or not all(isinstance(x, str) for x in server["extra_args"]):
        raise ValueError("server.extra_args must be a list of strings")
    authentication = config.get("authentication", {"enabled": False})
    if not isinstance(authentication, dict) or not isinstance(authentication.get("enabled", False), bool):
        raise ValueError("authentication.enabled must be true or false")
    if authentication.get("enabled", False):
        username = authentication.get("username")
        encoded_password = authentication.get("password_hash")
        if not isinstance(username, str) or not username.strip() or ":" in username:
            raise ValueError("authentication.username must be a non-empty name without a colon")
        if not isinstance(encoded_password, str) or not encoded_password.startswith("scrypt$"):
            raise ValueError("authentication.password_hash must be generated by setup.py")
        authentication = {
            "enabled": True,
            "username": username.strip(),
            "password_hash": encoded_password,
        }
    else:
        authentication = {"enabled": False, "username": "", "password_hash": ""}
    config["authentication"] = authentication
    config["_server_builds"] = load_server_builds(server.get("builds"))
    raw_opencode = config.get("opencode") if isinstance(config.get("opencode"), dict) else None
    user_settings = load_user_settings(server["executable"], raw_opencode)
    server["executable"] = user_settings["llama_server_executable"]
    config["openwebui_enabled"] = user_settings["openwebui_enabled"]
    config["openwebui_root"] = user_settings["openwebui_root"]
    config["openwebui_url"] = user_settings["openwebui_url"]
    config["openterminal_url"] = user_settings["openterminal_url"]
    config["librechat_root"] = user_settings["librechat_root"]
    config["librechat_url"] = user_settings["librechat_url"]
    config["vane_enabled"] = user_settings["vane_enabled"]
    config["vane_url"] = user_settings["vane_url"]
    config["llama_mayhem"] = user_settings["llama_mayhem"]
    config["opencode_sync"] = user_settings["opencode_sync"]
    config["opencode_config_path"] = user_settings["opencode_config_path"]
    config["opencode_app_path"] = user_settings["opencode_app_path"]
    config["_opencode"] = load_opencode_settings(raw_opencode, user_settings)
    config["_goose"] = load_goose_settings(config.get("goose"))
    config["_swampnet"] = load_swampnet_settings(config.get("swampnet"))
    config["_custom_services"] = load_custom_services(config.get("custom_services"))
    config["_networks"] = [ipaddress.ip_network(value, strict=False) for value in config["allowed_networks"]]
    config["_models_path"] = (CONFIG_PATH.parent / config["models_file"]).resolve()
    return config


# --- "Possibly a known model" fuzzy matching -------------------------------------------------
# Exact preset matching (ModelCardPresetLibrary.match) uses strict filename regexes. When those miss,
# these helpers compare family names, versions and parameter sizes so Add Model can *ask* whether a
# similar known model's presets should be applied. Nothing is ever applied without the user choosing it.
FUZZY_SHARD_PATTERN = re.compile(r"\d{5}[._-]of[._-]\d{5}")
FUZZY_QUANT_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:i?q\d(?:_[a-z0-9]+)*|tq\d_\d|f16|bf16|f32|fp16|fp8|ptq1_0|pq2_0|mxfp4|nvfp4)(?![a-z0-9])"
)
FUZZY_SIZE_PATTERN = re.compile(r"(?<![a-z0-9])([ae]?)(\d+(?:[._]\d+)?)([bm])(?![a-z0-9])")
FUZZY_WORD_PATTERN = re.compile(r"([a-z][a-z]+)(?:[\s._-]?v?(\d+(?:[._]\d+)?))?(?![a-z])")
FUZZY_NOISE_WORDS = frozenset({
    "gguf", "it", "ud", "xl", "xxs", "xs", "qat", "imatrix", "imat", "hf", "model", "models", "the", "of",
    "and", "by", "for", "with", "from", "split", "final", "release", "latest", "preview", "dev", "mlx",
    "awq", "gptq", "exl", "community", "lmstudio", "unsloth", "bartowski", "ggml", "org", "mradermacher",
    "thebloke", "ibm", "meta", "nvidia", "openai", "google", "microsoft", "mistralai", "openbmb", "ai",
})


def _fuzzy_number(value: str) -> str:
    value = value.replace("_", ".")
    while value.endswith(".0"):
        value = value[:-2]
    return value


def fuzzy_features(text: str) -> dict:
    normalized = text.lower().replace("\\", " ").replace("/", " ")
    normalized = FUZZY_SHARD_PATTERN.sub(" ", normalized)
    normalized = FUZZY_QUANT_PATTERN.sub(" ", normalized)
    sizes: set[str] = set()
    active: set[str] = set()

    def take_size(found: re.Match) -> str:
        prefix, number, unit = found.groups()
        label = f"{_fuzzy_number(number)}{unit}"
        if prefix == "a":
            active.add(label)
        else:
            sizes.add(f"{prefix}{label}")
        return " "

    normalized = FUZZY_SIZE_PATTERN.sub(take_size, normalized)
    words: list[tuple[str, str | None]] = []
    for found in FUZZY_WORD_PATTERN.finditer(normalized):
        word, version = found.group(1), found.group(2)
        if word in FUZZY_NOISE_WORDS:
            continue
        words.append((word, _fuzzy_number(version) if version else None))
    return {"words": words, "sizes": sizes, "active": active}


def fuzzy_score(file_text: str, candidate_text: str) -> tuple[float, list[str]] | None:
    """Score how much a candidate name looks like the same model as a file name. None = not similar."""
    file_features = fuzzy_features(file_text)
    candidate = fuzzy_features(candidate_text)
    if not file_features["words"] or not candidate["words"]:
        return None
    file_versions: dict[str, str | None] = {}
    for word, version in file_features["words"]:
        if word not in file_versions or (version and not file_versions[word]):
            file_versions[word] = version
    candidate_versions: dict[str, str | None] = {}
    for word, version in candidate["words"]:
        if word not in candidate_versions or (version and not candidate_versions[word]):
            candidate_versions[word] = version
    candidate_anchor = candidate["words"][0][0]
    file_anchor = file_features["words"][0][0]
    if candidate_anchor in file_versions:
        anchor = candidate_anchor
    elif file_anchor in candidate_versions:
        anchor = file_anchor
    else:
        return None

    score = 3.0
    reasons = [f"same model name \u201c{anchor}\u201d"]
    corroborated = False
    shared = [word for word in candidate_versions if word in file_versions]
    versioned = [word for word in [anchor, *shared] if file_versions.get(word) and candidate_versions.get(word)]
    if versioned:
        word = versioned[0]
        file_version, candidate_version = file_versions[word], candidate_versions[word]
        if file_version == candidate_version:
            score += 3
            corroborated = True
            reasons.append(f"same version {file_version}")
        elif file_version.split(".")[0] == candidate_version.split(".")[0]:
            # Same major version: nearer minor versions rank higher (1.7 is closer to 1.5 than to 1.0).
            try:
                nearness = max(0.0, 1.0 - abs(float(file_version) - float(candidate_version)))
            except ValueError:
                nearness = 0.0
            score += 0.5 + 0.5 * nearness
            reasons.append(f"close version ({file_version} vs {candidate_version})")
        else:
            score -= 1
            reasons.append(f"different version ({file_version} vs {candidate_version})")

    if file_features["sizes"] and candidate["sizes"]:
        overlap = file_features["sizes"] & candidate["sizes"]
        if overlap:
            score += 2
            corroborated = True
            reasons.append(f"same size {', '.join(sorted(item.upper() for item in overlap))}")
        else:
            score -= 2
            reasons.append(
                f"different size ({'/'.join(sorted(item.upper() for item in file_features['sizes']))} vs "
                f"{'/'.join(sorted(item.upper() for item in candidate['sizes']))})"
            )
    if file_features["active"] and candidate["active"]:
        if file_features["active"] & candidate["active"]:
            score += 1
            corroborated = True
            reasons.append(f"same active size A{'/'.join(sorted(item.upper() for item in file_features['active']))}")
        else:
            score -= 1
            reasons.append("different active size")

    others = [word for word in candidate_versions if word != anchor]
    shared_others = [word for word in others if word in file_versions]
    missing_others = [word for word in others if word not in file_versions]
    if shared_others:
        score += min(0.75 * len(shared_others), 2.25)
        corroborated = True
        reasons.append(f"also shares {', '.join(shared_others[:3])}")
    if missing_others:
        score -= min(0.75 * len(missing_others), 2.25)
        reasons.append(f"name differs by {', '.join(missing_others[:3])}")
    if not corroborated or score < 3:
        return None
    return score, reasons


def fuzzy_file_text(model_path: str) -> str:
    return Path(model_path.replace("\\", "/")).stem if model_path else ""


def fuzzy_texts_for_file(model_path: str, identity_names: list[str] | None = None) -> list[tuple[str, str]]:
    texts = [("file name", fuzzy_file_text(model_path))]
    for name in identity_names or []:
        texts.append((f"GGUF metadata \u201c{name}\u201d", name))
    return [(label, text) for label, text in texts if text]


def best_fuzzy_score(file_texts: list[tuple[str, str]], candidate_texts: list[str]) -> tuple[float, list[str]] | None:
    best: tuple[float, list[str]] | None = None
    for label, file_text in file_texts:
        for candidate_text in candidate_texts:
            if not candidate_text:
                continue
            result = fuzzy_score(file_text, candidate_text)
            if result is None:
                continue
            score, reasons = result
            if label != "file name":
                reasons = [*reasons, f"from {label}"]
            if best is None or score > best[0]:
                best = (score, reasons)
    return best


def gguf_identity_names(model_path: str) -> list[str]:
    """Model names recorded in the GGUF header (name, basename + size, base models), for fuzzy matching only."""
    try:
        path = Path(model_path)
        if not path.is_absolute() or path.suffix.lower() != ".gguf" or not path.is_file():
            return []
    except (OSError, ValueError):
        return []
    identity = _read_gguf_header_summary(path).get("identity") or {}
    names: list[str] = []
    basename = identity.get("general.basename")
    if basename:
        names.append(" ".join(part for part in (basename, identity.get("general.size_label")) if part))
    if identity.get("general.name"):
        names.append(identity["general.name"])
    names.extend(identity.get("base_models") or [])
    unique: list[str] = []
    for name in names:
        cleaned = str(name).strip()[:120]
        if cleaned and cleaned.lower() not in {item.lower() for item in unique}:
            unique.append(cleaned)
    return unique[:6]


class ModelCardPresetLibrary:
    def __init__(self, path: Path):
        self.path = path
        self.entries: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self.reload()

    def reload(self) -> None:
        with self.path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("version") != 1 or not isinstance(data.get("entries"), list):
            raise ValueError("preset-library.json must contain version 1 and an entries list")
        entries: list[dict] = []
        ids: set[str] = set()
        for entry in data["entries"]:
            entry_id = entry.get("id")
            if not isinstance(entry_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", entry_id):
                raise ValueError(f"Invalid preset library id: {entry_id!r}")
            if entry_id in ids:
                raise ValueError(f"Duplicate preset library id: {entry_id}")
            ids.add(entry_id)
            if not isinstance(entry.get("name"), str) or not entry["name"].strip():
                raise ValueError(f"{entry_id}.name is required")
            source = entry.get("source")
            if not isinstance(source, dict) or not all(isinstance(source.get(key), str) and source[key].strip() for key in ("publisher", "url", "checked_at")):
                raise ValueError(f"{entry_id}.source must contain publisher, url, and checked_at")
            parsed_source = urlparse(source["url"])
            if parsed_source.scheme != "https" or not parsed_source.netloc:
                raise ValueError(f"{entry_id}.source.url must be an HTTPS address")
            patterns = entry.get("patterns")
            if not isinstance(patterns, list) or not patterns or not all(isinstance(pattern, str) and pattern for pattern in patterns):
                raise ValueError(f"{entry_id}.patterns must be a non-empty list")
            for pattern in patterns:
                re.compile(pattern, re.IGNORECASE)
            preset_status = entry.get("preset_status", "documented")
            if preset_status not in {"documented", "reference", "no-documented-preset"}:
                raise ValueError(f"{entry_id}.preset_status is invalid")
            profiles = entry.get("profiles")
            if not isinstance(profiles, list):
                raise ValueError(f"{entry_id}.profiles must be a list")
            if not profiles and preset_status != "no-documented-preset":
                raise ValueError(f"{entry_id}.profiles may be empty only when no documented preset exists")
            if profiles and preset_status == "no-documented-preset":
                raise ValueError(f"{entry_id} cannot contain profiles when preset_status is no-documented-preset")
            settings_note = entry.get("settings_note", "")
            if not isinstance(settings_note, str) or len(settings_note) > 600:
                raise ValueError(f"{entry_id}.settings_note must be text of at most 600 characters")
            profile_names: set[str] = set()
            for profile in profiles:
                for key in ("name", "mode", "sampling"):
                    if key not in profile:
                        raise ValueError(f"A profile in {entry_id} is missing {key}")
                if not isinstance(profile["name"], str) or not profile["name"].strip() or profile["name"] in profile_names:
                    raise ValueError(f"{entry_id} contains an invalid or duplicate profile name")
                profile_names.add(profile["name"])
                if not isinstance(profile["mode"], str) or not profile["mode"].strip():
                    raise ValueError(f"{entry_id}.{profile['name']}.mode is required")
                sampling = profile["sampling"]
                if not isinstance(sampling, dict) or not sampling or not set(sampling).issubset(SAMPLING_KEYS):
                    raise ValueError(f"{entry_id}.{profile['name']}.sampling must contain documented sampling fields only")
                normalize_options(sampling)
                if "reasoning" in profile and profile["reasoning"] not in {"on", "off", "auto"}:
                    raise ValueError(f"{entry_id}.{profile['name']}.reasoning must be on, off, or auto")
                generation = profile.get("generation", {})
                if not isinstance(generation, dict) or not set(generation).issubset(GENERATION_KEYS):
                    raise ValueError(f"{entry_id}.{profile['name']}.generation contains unsupported fields")
                normalize_options(generation)
                # Optional, for models whose modes need their own context, memory settings or llama-server arguments.
                if "context" in profile:
                    normalize_options({"context": profile["context"]})
                if "performance" in profile:
                    performance = profile["performance"]
                    if not isinstance(performance, dict) or set(performance) != set(PERFORMANCE_KEYS):
                        raise ValueError(f"{entry_id}.{profile['name']}.performance must contain all supported performance fields")
                    normalize_options(performance)
                ModelRegistry._validate_extra_args(profile.get("extra_args"), f"{entry_id}.{profile['name']}.extra_args")
            entries.append(copy.deepcopy(entry))
        self.entries = entries
        self._by_id = {entry["id"]: entry for entry in entries}

    @staticmethod
    def _haystacks(model_path: str, name: str = "", mmproj_path: str = "") -> tuple[str, str]:
        del name  # Display names are intentionally not trusted for preset matching.
        return (
            model_path.replace("\\", "/").lower(),
            mmproj_path.replace("\\", "/").lower(),
        )

    def match(self, model_path: str, name: str = "", mmproj_path: str = "") -> dict | None:
        model_haystack, projector_haystack = self._haystacks(model_path, name, mmproj_path)
        for entry in self.entries:
            if any(re.search(pattern, model_haystack, re.IGNORECASE) for pattern in entry["patterns"]):
                return copy.deepcopy(entry)
        if projector_haystack:
            for entry in self.entries:
                if any(re.search(pattern, projector_haystack, re.IGNORECASE) for pattern in entry["patterns"]):
                    return copy.deepcopy(entry)
        return None

    def match_for_id(self, preset_id: str, model_path: str, name: str = "", mmproj_path: str = "") -> dict | None:
        entry = self._by_id.get(preset_id)
        if entry is None:
            return None
        model_haystack, projector_haystack = self._haystacks(model_path, name, mmproj_path)
        if not any(
            re.search(pattern, haystack, re.IGNORECASE)
            for haystack in (model_haystack, projector_haystack)
            if haystack
            for pattern in entry["patterns"]
        ):
            return None
        return copy.deepcopy(entry)

    def get(self, preset_id: str) -> dict | None:
        """A library entry by id with no filename check: only for a possible match the user confirmed."""
        entry = self._by_id.get(preset_id)
        return copy.deepcopy(entry) if entry is not None else None

    def possible_matches(self, model_path: str, identity_names: list[str] | None = None, limit: int = 3) -> list[dict]:
        """Entries whose names look like this file even though no strict pattern matched."""
        file_texts = fuzzy_texts_for_file(model_path, identity_names)
        found: list[dict] = []
        for entry in self.entries:
            result = best_fuzzy_score(file_texts, [entry["name"]])
            if result is None:
                continue
            score, reasons = result
            found.append({**self._public_entry(entry), "kind": "library", "score": round(score, 2), "reasons": reasons})
        found.sort(key=lambda item: item["score"], reverse=True)
        return found[:limit]

    def public_match(self, model_path: str, name: str = "", mmproj_path: str = "") -> dict | None:
        entry = self.match(model_path, name, mmproj_path)
        if entry is None:
            return None
        return self._public_entry(entry)

    @staticmethod
    def _public_entry(entry: dict) -> dict:
        return {
            "id": entry["id"],
            "name": entry["name"],
            "preset_status": entry.get("preset_status", "documented"),
            "source": entry["source"],
            "profiles": [
                {
                    "name": profile["name"],
                    "mode": profile["mode"],
                    "reasoning": profile.get("reasoning"),
                    "sampling": profile["sampling"],
                    "generation": profile.get("generation", {}),
                    "context": profile.get("context"),
                    "performance": copy.deepcopy(profile.get("performance")),
                }
                for profile in entry["profiles"]
            ],
        }


class ModelRegistry:
    def __init__(self, path: Path, preset_library: ModelCardPresetLibrary):
        self.path = path
        self.preset_library = preset_library
        self.backup_dir = path.parent / "registry-backups"
        self.lock = threading.RLock()
        self.data: dict = {}
        self._profiles: dict[str, tuple[dict, dict]] = {}
        self.on_change = None
        self.reload()

    @staticmethod
    def _validate_path(raw_value, label: str, required: bool = True) -> str | None:
        if raw_value in (None, "") and not required:
            return None
        if not isinstance(raw_value, str) or not raw_value.strip():
            raise ValueError(f"{label} is required")
        path = Path(raw_value.strip())
        if not path.is_absolute():
            raise ValueError(f"{label} must be an absolute path")
        if path.suffix.lower() != ".gguf":
            raise ValueError(f"{label} must point to a .gguf file")
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
        return str(path)

    @staticmethod
    def _validate_extra_args(value, label: str) -> None:
        if value is None:
            return
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{label} must be a list of strings")

    @staticmethod
    def _validate_strata_block(model_id: str, strata) -> None:
        """The card's Strata files: trunk_path (the trunk-view GGUF), pack_path (iq_pack output with the tokenizer),
        and optionally expert_profile, mtp_path (drafter runtime folder), mtp_spec and model_name."""
        if not isinstance(strata, dict):
            raise ValueError(f"{model_id}.strata must be an object")
        unknown = set(strata) - {"trunk_path", "pack_path", "expert_profile", "mtp_path", "mtp_spec", "model_name"}
        if unknown:
            raise ValueError(f"{model_id}.strata has unknown keys: {', '.join(sorted(unknown))}")
        ModelRegistry._validate_path(strata.get("trunk_path"), f"{model_id} Strata trunk view")
        pack = strata.get("pack_path")
        if not isinstance(pack, str) or not Path(pack).is_absolute():
            raise ValueError(f"{model_id}.strata.pack_path must be an absolute folder path")
        if not (Path(pack) / "native_experts.txt").is_file() or not (Path(pack) / "tokenizer" / "vocab.json").is_file():
            raise FileNotFoundError(f"{model_id} Strata pack is incomplete or missing: {pack}")
        profile_file = strata.get("expert_profile")
        if profile_file not in (None, "") and (not isinstance(profile_file, str) or not Path(profile_file).is_file()):
            raise FileNotFoundError(f"{model_id} Strata expert profile not found: {profile_file}")
        mtp_path = strata.get("mtp_path")
        if mtp_path not in (None, "") and (not isinstance(mtp_path, str) or not (Path(mtp_path) / "experts.bin").is_file()):
            raise FileNotFoundError(f"{model_id} Strata MTP drafter runtime not found: {mtp_path}")
        spec = strata.get("mtp_spec", STRATA_DEFAULT_MTP_SPEC)
        if not isinstance(spec, int) or isinstance(spec, bool) or not 1 <= spec <= 8:
            raise ValueError(f"{model_id}.strata.mtp_spec must be a whole number from 1 to 8")
        name = strata.get("model_name")
        if name is not None and (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", name)):
            raise ValueError(f"{model_id}.strata.model_name must be a plain model id")

    @staticmethod
    def _validate_strata_options(profile_id: str, options) -> None:
        if options is None:
            return
        if not isinstance(options, dict):
            raise ValueError(f"{profile_id}.strata must be an object")
        unknown = set(options) - set(STRATA_OPTION_DEFAULTS)
        if unknown:
            raise ValueError(f"{profile_id}.strata has unknown keys: {', '.join(sorted(unknown))}")
        merged = {**STRATA_OPTION_DEFAULTS, **options}
        if merged["kv"] not in STRATA_KV_TYPES:
            raise ValueError(f"{profile_id}.strata.kv must be one of: {', '.join(STRATA_KV_TYPES)}")
        if merged["effort"] not in STRATA_EFFORTS:
            raise ValueError(f"{profile_id}.strata.effort must be one of: {', '.join(STRATA_EFFORTS)}")
        if merged["expert_cache"] != "auto" and not re.fullmatch(r"\d{1,6}", str(merged["expert_cache"])):
            raise ValueError(f"{profile_id}.strata.expert_cache must be auto or a whole number")
        for key, low, high in (("kv_resident", 1024, 1_048_576), ("prefill", 256, 65_536), ("vram_reserve_mib", 0, 16_384)):
            value = merged[key]
            if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
                raise ValueError(f"{profile_id}.strata.{key} must be a whole number from {low} to {high}")

    def _validate_model(self, model: dict, profile_ids: set[str]) -> None:
        for key in ("id", "name", "family", "model_path", "alias", "quant", "context", "profiles"):
            if key not in model:
                raise ValueError(f"Model is missing {key}")
        if not isinstance(model["id"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", model["id"]):
            raise ValueError(f"Invalid model id: {model.get('id')!r}")
        self._validate_path(model["model_path"], "Model path")
        self._validate_path(model.get("mmproj_path"), "Projector path", required=False)
        self._validate_path(model.get("ple_path"), "N-gram / PLE shard path", required=False)
        normalize_options({"context": model["context"]})
        self._validate_extra_args(model.get("extra_args"), f"{model['id']}.extra_args")
        server_build = model.get("server_build")
        if server_build is not None:
            if not isinstance(server_build, str) or server_build == "default" or not re.fullmatch(SERVER_BUILD_ID_PATTERN, server_build):
                raise ValueError(f"{model['id']}.server_build must be a configured llama.cpp build id")
        if "mtp_supported" in model and not isinstance(model["mtp_supported"], bool):
            raise ValueError(f"{model['id']}.mtp_supported must be true or false")
        if "mtp_draft_n_max" in model:
            draft_max = model["mtp_draft_n_max"]
            if not isinstance(draft_max, int) or isinstance(draft_max, bool) or not 1 <= draft_max <= 16:
                raise ValueError(f"{model['id']}.mtp_draft_n_max must be a whole number from 1 to 16")
        if not isinstance(model.get("tray_hidden", False), bool):
            raise ValueError(f"{model['id']}.tray_hidden must be true or false")
        settings_note = model.get("settings_note", "")
        if not isinstance(settings_note, str) or len(settings_note) > 600:
            raise ValueError(f"{model['id']}.settings_note must be text of at most 600 characters")
        environment = model.get("environment", {})
        if not isinstance(environment, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in environment.items()):
            raise ValueError(f"{model['id']}.environment must contain string values")
        if not isinstance(model["profiles"], list) or not model["profiles"]:
            raise ValueError(f"{model['id']} must contain at least one profile")
        strata = model.get("strata")
        if strata is not None:
            self._validate_strata_block(model["id"], strata)
        if model.get("engine", "llama.cpp") not in ENGINES:
            raise ValueError(f"{model['id']}.engine must be one of: {', '.join(ENGINES)}")
        if model.get("engine") == "strata" and strata is None:
            raise ValueError(f"{model['id']} selects the Strata engine but has no strata block")

        for profile in model["profiles"]:
            for key in ("id", "name", "mode", "vision", "reasoning", "sampling"):
                if key not in profile:
                    raise ValueError(f"A profile in {model['id']} is missing {key}")
            profile_id = profile["id"]
            if not isinstance(profile_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", profile_id):
                raise ValueError(f"Invalid profile id: {profile_id!r}")
            if profile_id in profile_ids:
                raise ValueError(f"Duplicate profile id: {profile_id}")
            profile_ids.add(profile_id)
            if not isinstance(profile["vision"], bool):
                raise ValueError(f"{profile_id}.vision must be true or false")
            if profile["vision"] and not model.get("mmproj_path"):
                raise ValueError(f"{profile_id} enables vision without a projector")
            if profile["reasoning"] not in {"on", "off", "auto"}:
                raise ValueError(f"{profile_id}.reasoning must be on, off, or auto")
            normalize_options(generation_defaults(profile))
            if set(profile["sampling"]) != set(SAMPLING_KEYS):
                raise ValueError(f"{profile_id}.sampling must contain all supported sampling fields")
            normalize_options(profile["sampling"])
            if "context" in profile:
                normalize_options({"context": profile["context"]})
            if "performance" in profile:
                if not isinstance(profile["performance"], dict) or set(profile["performance"]) != set(PERFORMANCE_KEYS):
                    raise ValueError(f"{profile_id}.performance must contain all supported performance fields")
                performance = normalize_options(profile["performance"])
                if performance["ubatch_size"] > performance["batch_size"]:
                    raise ValueError(f"{profile_id}.performance ubatch_size cannot exceed batch_size")
            engine = profile.get("engine", "llama.cpp")
            if engine not in ENGINES:
                raise ValueError(f"{profile_id}.engine must be one of: {', '.join(ENGINES)}")
            if engine == "strata":
                if strata is None:
                    raise ValueError(f"{profile_id} uses the Strata engine but {model['id']} has no strata block")
                self._validate_strata_options(profile_id, profile.get("strata"))
            elif "strata" in profile:
                raise ValueError(f"{profile_id}.strata is only for profiles with engine strata")
            if "mtp" in profile:
                if not isinstance(profile["mtp"], bool):
                    raise ValueError(f"{profile_id}.mtp must be true or false")
                if profile["mtp"] and engine == "strata" and not strata.get("mtp_path"):
                    raise ValueError(f"{profile_id} enables MTP but {model['id']}.strata has no mtp_path")
                if profile["mtp"] and engine != "strata" and not model.get("mtp_supported"):
                    raise ValueError(f"{profile_id} enables MTP without model mtp_supported")
            self._validate_extra_args(profile.get("extra_args"), f"{profile_id}.extra_args")

    def reload(self) -> None:
        with self.lock:
            with self.path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("version") != 1 or not isinstance(data.get("models"), list):
                raise ValueError("models.json must contain version 1 and a models list")
            model_ids: set[str] = set()
            profile_ids: set[str] = set()
            profiles: dict[str, tuple[dict, dict]] = {}
            for model in data["models"]:
                if model.get("id") in model_ids:
                    raise ValueError(f"Duplicate model id: {model.get('id')}")
                self._validate_model(model, profile_ids)
                model_ids.add(model["id"])
                for profile in model["profiles"]:
                    profiles[profile["id"]] = (model, profile)
            self.data = data
            self._profiles = profiles
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:
                LOGGER.exception("Model registry change hook failed")

    def launch_menu(self) -> list[dict]:
        """Models and their profiles, for the tray's Launch submenu (models hidden from the tray are left out)."""
        with self.lock:
            return [
                {
                    "id": model["id"],
                    "name": model["name"],
                    "profiles": [
                        {"id": profile["id"], "name": profile["name"]}
                        for profile in engine_profiles(model)
                    ],
                }
                for model in self.data["models"]
                if not model.get("tray_hidden", False)
            ]

    def _write_registry(self, updated: dict) -> None:
        """Validate, back up the current models.json, write atomically, and reload. Caller holds self.lock."""
        profile_ids: set[str] = set()
        for item in updated["models"]:
            self._validate_model(item, profile_ids)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        shutil.copy2(self.path, self.backup_dir / f"models-{stamp}.json")
        temp_path = self.path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(updated, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, self.path)
        self.reload()

    def update_model_tray(self, model_id, visible) -> dict:
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("A model id is required")
        if not isinstance(visible, bool):
            raise ValueError("visible must be true or false")
        with self.lock:
            updated = copy.deepcopy(self.data)
            model = next((item for item in updated["models"] if item["id"] == model_id), None)
            if model is None:
                raise KeyError("Unknown model")
            if visible:
                model.pop("tray_hidden", None)
            else:
                model["tray_hidden"] = True
            self._write_registry(updated)
            LOGGER.info("Updated model tray visibility: id=%s visible=%s", model_id, visible)
            return {"id": model_id, "name": model["name"], "tray_visible": visible}

    def similar_cards(self, model_path: str, identity_names: list[str] | None = None, limit: int = 3) -> list[dict]:
        """Registered model cards that look like the same model, so their profiles can be copied."""
        file_texts = fuzzy_texts_for_file(model_path, identity_names)
        with self.lock:
            models = copy.deepcopy(self.data["models"])
        target = os.path.normcase(os.path.normpath(model_path)) if model_path else ""
        candidates: list[dict] = []
        for model in models:
            card_texts = [model["name"], fuzzy_file_text(model["model_path"])]
            result = best_fuzzy_score(file_texts, card_texts)
            if result is None:
                continue
            score, reasons = result
            if target and os.path.normcase(os.path.normpath(model["model_path"])) == target:
                reasons = ["this exact file is already registered as this card", *reasons]
                score += 5
            candidates.append({
                "kind": "card",
                "id": model["id"],
                "name": model["name"],
                "family": model["family"],
                "model_file": Path(model["model_path"]).name,
                "server_build": model.get("server_build", "default"),
                "mtp_supported": bool(model.get("mtp_supported", False)),
                "context": model["context"],
                "preset_library_id": model.get("preset_library_id"),
                "score": round(score, 2),
                "reasons": reasons,
                "profiles": [
                    {
                        "name": profile["name"],
                        "mode": profile["mode"],
                        "reasoning": profile.get("reasoning"),
                        "vision": bool(profile.get("vision")),
                        "mtp": bool(profile.get("mtp", False)),
                        "context": profile.get("context", model["context"]),
                        "sampling": profile["sampling"],
                        "generation": {
                            key: profile[key]
                            for key in ("n_predict", "reasoning_budget", "reasoning_preserve")
                            if key in profile
                        },
                        "performance": copy.deepcopy(profile.get("performance")),
                    }
                    for profile in model["profiles"]
                ],
            })
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates[:limit]

    def catalog(self) -> list[dict]:
        with self.lock:
            items: list[dict] = []
            for model in self.data["models"]:
                for profile in model["profiles"]:
                    recommended = {
                        "context": profile.get("context", model["context"]),
                        **profile["sampling"],
                    }
                    projector_path = model.get("mmproj_path")
                    ple_path = model.get("ple_path")
                    items.append({
                        "id": profile["id"],
                        "model_id": model["id"],
                        "family": model["family"],
                        "group": model["name"],
                        "name": f"{model['name']} — {profile['name']}",
                        "mode": profile["mode"],
                        "quant": model["quant"],
                        "vision": profile["vision"],
                        "projector": Path(projector_path).name if projector_path else None,
                        "ple": Path(ple_path).name if ple_path else None,
                        "recommended": recommended,
                        "generation": generation_defaults(profile),
                        "performance": copy.deepcopy(profile.get("performance")),
                        "customizable": True,
                        "source": model.get("source", "built-in"),
                        "server_build": model.get("server_build", "default"),
                        "engine": profile_engine(profile),
                        "model_engine": model_engine(model),
                        "strata_available": bool(model.get("strata")),
                        "strata": strata_options(profile) if profile_engine(profile) == "strata" else None,
                        "mtp_supported": profile_mtp_available(model, profile),
                        "mtp": bool(profile.get("mtp", False)),
                        "tray_visible": not model.get("tray_hidden", False),
                        "model_file": Path(model["model_path"]).name,
                        "settings_note": model.get("settings_note", ""),
                    })
            return items

    def resolve(self, profile_id: str) -> tuple[dict, dict]:
        with self.lock:
            pair = self._profiles.get(profile_id)
            if pair is None:
                raise KeyError("Unknown profile")
            return copy.deepcopy(pair[0]), copy.deepcopy(pair[1])

    def update_profile_performance(self, profile_id: str, raw_performance) -> dict:
        if not isinstance(raw_performance, dict) or set(raw_performance) != set(PERFORMANCE_KEYS):
            raise ValueError("Performance preset must contain every supported performance field")
        performance = normalize_options(raw_performance)
        if performance["ubatch_size"] > performance["batch_size"]:
            raise ValueError("ubatch_size cannot be greater than batch_size")

        with self.lock:
            if profile_id not in self._profiles:
                raise KeyError("Unknown profile")
            updated = copy.deepcopy(self.data)
            updated_profile = None
            profile_ids: set[str] = set()
            for model in updated["models"]:
                for profile in model["profiles"]:
                    if profile["id"] == profile_id:
                        profile["performance"] = performance
                        updated_profile = profile
                self._validate_model(model, profile_ids)
            if updated_profile is None:
                raise KeyError("Unknown profile")

            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(self.path, self.backup_dir / f"models-{stamp}.json")
            temp_path = self.path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(updated, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            self.reload()
            LOGGER.info("Updated performance preset: profile=%s", profile_id)
            return next(item for item in self.catalog() if item["id"] == profile_id)

    def save_profile_settings(self, profile_id: str, action: str, raw_settings, profile_name=None) -> dict:
        if action not in {"overwrite", "new"}:
            raise ValueError("action must be overwrite or new")
        if not isinstance(raw_settings, dict) or set(raw_settings) - {"mtp"} != {"vision", "context", "sampling", "generation", "performance"}:
            raise ValueError("Preset settings must include vision, context, sampling, generation, and performance (mtp is optional)")
        if not isinstance(raw_settings["vision"], bool):
            raise ValueError("vision must be true or false")
        if "mtp" in raw_settings and not isinstance(raw_settings["mtp"], bool):
            raise ValueError("mtp must be true or false")
        context = normalize_options({"context": raw_settings["context"]})["context"]
        if not isinstance(raw_settings["sampling"], dict) or set(raw_settings["sampling"]) != set(SAMPLING_KEYS):
            raise ValueError("sampling must contain all supported sampling fields")
        sampling = normalize_options(raw_settings["sampling"])
        if not isinstance(raw_settings["generation"], dict) or set(raw_settings["generation"]) != set(GENERATION_KEYS):
            raise ValueError("generation must contain all supported reasoning and output fields")
        generation = normalize_options(raw_settings["generation"])
        if not isinstance(raw_settings["performance"], dict) or set(raw_settings["performance"]) != set(PERFORMANCE_KEYS):
            raise ValueError("performance must contain all supported performance fields")
        performance = normalize_options(raw_settings["performance"])
        if performance["ubatch_size"] > performance["batch_size"]:
            raise ValueError("ubatch_size cannot be greater than batch_size")
        if action == "new":
            if not isinstance(profile_name, str) or not profile_name.strip() or len(profile_name.strip()) > 60:
                raise ValueError("A new preset name is required and must be at most 60 characters")
            profile_name = profile_name.strip()

        with self.lock:
            if profile_id not in self._profiles:
                raise KeyError("Unknown profile")
            updated = copy.deepcopy(self.data)
            saved_id = profile_id
            found = False
            existing_ids = {profile["id"] for model in updated["models"] for profile in model["profiles"]}
            for model in updated["models"]:
                for index, profile in enumerate(list(model["profiles"])):
                    if profile["id"] != profile_id:
                        continue
                    found = True
                    if raw_settings["vision"] and not model.get("mmproj_path"):
                        raise ValueError("Image input cannot be enabled without a projector")
                    if raw_settings.get("mtp") and not profile_mtp_available(model, profile):
                        raise ValueError("MTP speculative decoding cannot be enabled for a model without an MTP head")
                    saved_profile = copy.deepcopy(profile)
                    if action == "new":
                        base_id = f"{profile_id[:54]}-{slugify(profile_name)}"[:88].rstrip("-")
                        saved_id = base_id
                        suffix = 2
                        while saved_id in existing_ids:
                            saved_id = f"{base_id[:89]}-{suffix}"
                            suffix += 1
                        saved_profile["id"] = saved_id
                        saved_profile["name"] = profile_name
                        saved_profile["mode"] = profile_name
                    saved_profile["vision"] = raw_settings["vision"]
                    if "mtp" in raw_settings:
                        if raw_settings["mtp"]:
                            saved_profile["mtp"] = True
                        else:
                            saved_profile.pop("mtp", None)
                    saved_profile["context"] = context
                    saved_profile["sampling"] = {key: sampling[key] for key in SAMPLING_KEYS}
                    saved_profile["reasoning"] = generation["reasoning"]
                    saved_profile["n_predict"] = generation["n_predict"]
                    saved_profile["reasoning_budget"] = generation["reasoning_budget"]
                    saved_profile["reasoning_preserve"] = generation["reasoning_preserve"]
                    saved_profile["performance"] = {key: performance[key] for key in PERFORMANCE_KEYS}
                    if action == "new":
                        model["profiles"].append(saved_profile)
                    else:
                        model["profiles"][index] = saved_profile
                    break
                if found:
                    break
            if not found:
                raise KeyError("Unknown profile")

            profile_ids: set[str] = set()
            for model in updated["models"]:
                self._validate_model(model, profile_ids)
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(self.path, self.backup_dir / f"models-{stamp}.json")
            temp_path = self.path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(updated, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            self.reload()
            LOGGER.info("Saved full preset: source=%s saved=%s action=%s", profile_id, saved_id, action)
            return next(item for item in self.catalog() if item["id"] == saved_id)

    def remove_model(self, model_id: str) -> dict:
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("A model id is required")
        with self.lock:
            removed = next((model for model in self.data["models"] if model["id"] == model_id), None)
            if removed is None:
                raise KeyError("Unknown model")
            updated = copy.deepcopy(self.data)
            updated["models"] = [model for model in updated["models"] if model["id"] != model_id]
            profile_ids: set[str] = set()
            for model in updated["models"]:
                self._validate_model(model, profile_ids)

            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(self.path, self.backup_dir / f"models-{stamp}.json")
            temp_path = self.path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(updated, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            self.reload()
            LOGGER.info("Removed model from launcher registry only: id=%s name=%s", model_id, removed["name"])
            return {"id": model_id, "name": removed["name"]}

    def update_model_group(self, model_id: str, raw_group) -> dict:
        if not isinstance(raw_group, str) or not raw_group.strip() or len(raw_group.strip()) > 60:
            raise ValueError("Group is required and must be at most 60 characters")
        group = raw_group.strip()
        with self.lock:
            updated = copy.deepcopy(self.data)
            model = next((item for item in updated["models"] if item["id"] == model_id), None)
            if model is None:
                raise KeyError("Unknown model")
            model["family"] = group
            profile_ids: set[str] = set()
            for item in updated["models"]:
                self._validate_model(item, profile_ids)
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(self.path, self.backup_dir / f"models-{stamp}.json")
            temp_path = self.path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(updated, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            self.reload()
            LOGGER.info("Updated model group: id=%s group=%s", model_id, group)
            return {"id": model_id, "name": model["name"], "group": group}

    def update_model_build(self, model_id: str, build_id) -> dict:
        """The card's build menu: a llama.cpp build id (and the llama.cpp engine), or "strata" (the Strata engine;
        the llama.cpp build is kept for when llama.cpp is chosen again)."""
        if not isinstance(build_id, str) or not (build_id in ("default", "strata") or re.fullmatch(SERVER_BUILD_ID_PATTERN, build_id)):
            raise ValueError("A valid llama.cpp build id is required")
        with self.lock:
            updated = copy.deepcopy(self.data)
            model = next((item for item in updated["models"] if item["id"] == model_id), None)
            if model is None:
                raise KeyError("Unknown model")
            if build_id == "strata":
                if not model.get("strata"):
                    raise ValueError(f"{model['name']} has no prepared Strata files")
                model["engine"] = "strata"
            elif build_id == "default":
                model.pop("engine", None)
                model.pop("server_build", None)
            else:
                model.pop("engine", None)
                model["server_build"] = build_id
            profile_ids: set[str] = set()
            for item in updated["models"]:
                self._validate_model(item, profile_ids)
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            shutil.copy2(self.path, self.backup_dir / f"models-{stamp}.json")
            temp_path = self.path.with_suffix(".json.tmp")
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(updated, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
            self.reload()
            LOGGER.info("Updated model llama.cpp build: id=%s build=%s", model_id, build_id)
            return {"id": model_id, "name": model["name"], "server_build": build_id}

    def add_model(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Model definition must be a JSON object")
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
            raise ValueError("Model name is required and must be at most 100 characters")
        family = payload.get("family", "Custom")
        if not isinstance(family, str) or not family.strip() or len(family.strip()) > 60:
            raise ValueError("Family is required and must be at most 60 characters")
        alias = payload.get("alias") or slugify(name)
        quant = payload.get("quant") or "Custom"
        profile_name = payload.get("profile_name") or "Default"
        for label, value, limit in (("Alias", alias, 100), ("Quant", quant, 60), ("Profile name", profile_name, 60)):
            if not isinstance(value, str) or not value.strip() or len(value.strip()) > limit:
                raise ValueError(f"{label} is invalid")

        model_path = self._validate_path(payload.get("model_path"), "Model path")
        mmproj_path = self._validate_path(payload.get("mmproj_path"), "Projector path", required=False)
        ple_path = self._validate_path(payload.get("ple_path"), "N-gram / PLE shard path", required=False)
        vision = payload.get("vision", False)
        no_mmap = payload.get("no_mmap", False)
        mtp_supported = payload.get("mtp_supported", False)
        if not isinstance(vision, bool) or not isinstance(no_mmap, bool) or not isinstance(mtp_supported, bool):
            raise ValueError("vision, no_mmap, and mtp_supported must be true or false")
        if vision and not mmproj_path:
            raise ValueError("Vision requires a projector path")
        mtp_draft_n_max = payload.get("mtp_draft_n_max", MTP_DEFAULT_DRAFT_N_MAX)
        if not isinstance(mtp_draft_n_max, int) or isinstance(mtp_draft_n_max, bool) or not 1 <= mtp_draft_n_max <= 16:
            raise ValueError("mtp_draft_n_max must be a whole number from 1 to 16")
        server_build = payload.get("server_build")
        if server_build in (None, "", "default"):
            server_build = None
        elif not isinstance(server_build, str) or not re.fullmatch(SERVER_BUILD_ID_PATTERN, server_build):
            raise ValueError("server_build must be a configured llama.cpp build id")

        options = normalize_options(payload.get("defaults", {}))
        context = options.pop("context", 32768)
        sampling = dict(DEFAULT_SAMPLING)
        sampling.update(options)
        reasoning = payload.get("reasoning", "auto")
        if reasoning not in {"on", "off", "auto"}:
            raise ValueError("reasoning must be on, off, or auto")
        preset_id = payload.get("preset_id")
        if preset_id is not None and (not isinstance(preset_id, str) or not preset_id):
            raise ValueError("preset_id must be a non-empty string")
        preset_confirmed = payload.get("preset_confirmed", False)
        if not isinstance(preset_confirmed, bool):
            raise ValueError("preset_confirmed must be true or false")
        copy_from_id = payload.get("copy_profiles_from")
        if copy_from_id is not None and (not isinstance(copy_from_id, str) or not copy_from_id):
            raise ValueError("copy_profiles_from must be a model id")
        if copy_from_id and preset_id:
            raise ValueError("Choose either creator presets or another card's profiles, not both")
        if preset_id and preset_confirmed:
            # The user confirmed a "possibly known model" suggestion, so the strict filename check is skipped.
            preset = self.preset_library.get(preset_id)
            if preset is None:
                raise ValueError("The selected creator preset no longer exists")
        else:
            preset = self.preset_library.match_for_id(preset_id, model_path, name.strip(), mmproj_path or "") if preset_id else None
            if preset_id and preset is None:
                raise ValueError("The selected creator preset does not match this model")

        with self.lock:
            copy_source = None
            if copy_from_id:
                copy_source = next((item for item in self.data["models"] if item["id"] == copy_from_id), None)
                if copy_source is None:
                    raise ValueError("The card to copy profiles from no longer exists")
                copy_source = copy.deepcopy(copy_source)
                context = copy_source["context"]
                source_preset_id = copy_source.get("preset_library_id")
                if source_preset_id:
                    preset = self.preset_library.get(source_preset_id)
            existing_model_ids = {model["id"] for model in self.data["models"]}
            existing_profile_ids = set(self._profiles)
            base_id = slugify(name)
            model_id = base_id
            suffix = 2
            while model_id in existing_model_ids:
                model_id = f"{base_id[:58]}-{suffix}"
                suffix += 1
            used_profile_ids = set(existing_profile_ids)

            def unique_profile_id(label: str) -> str:
                profile_base = f"user-{model_id[:48]}-{slugify(label)[:35]}"[:88].rstrip("-")
                candidate = profile_base
                profile_suffix = 2
                while candidate in used_profile_ids:
                    candidate = f"{profile_base[:89]}-{profile_suffix}"
                    profile_suffix += 1
                used_profile_ids.add(candidate)
                return candidate

            profiles: list[dict] = []
            wizard_profiles = payload.get("wizard_profiles")
            raw_strata = payload.get("strata")
            card_engine = payload.get("engine")
            if card_engine is not None and card_engine not in ENGINES:
                raise ValueError(f"engine must be one of: {', '.join(ENGINES)}")
            if wizard_profiles is not None:
                if not isinstance(wizard_profiles, list) or not wizard_profiles:
                    raise ValueError("wizard_profiles must be a non-empty list")
                for raw_profile in wizard_profiles:
                    if not isinstance(raw_profile, dict):
                        raise ValueError("Each wizard profile must be an object")
                    prof = copy.deepcopy(raw_profile)
                    prof["id"] = unique_profile_id(str(prof.get("name") or "default"))
                    prof["vision"] = bool(prof.get("vision", False)) and bool(mmproj_path)
                    if prof.get("engine") == "strata" and not raw_strata:
                        raise ValueError("Strata profiles require a strata block")
                    if prof.get("mtp") and not (
                        (prof.get("engine") == "strata" and isinstance(raw_strata, dict) and raw_strata.get("mtp_path"))
                        or (prof.get("engine") != "strata" and mtp_supported)
                    ):
                        prof["mtp"] = False
                    if no_mmap and prof.get("engine") != "strata":
                        prof["no_mmap"] = True
                    profiles.append(prof)
            elif copy_source is not None:
                source_profiles = copy_source["profiles"]
                if not mmproj_path:
                    # Image-only profiles make no sense without a projector; keep them only if nothing else is left.
                    source_profiles = [item for item in source_profiles if not item.get("vision")] or source_profiles
                # Strata profiles need the card's own prepared Strata files, which a new card does not have yet.
                source_profiles = [item for item in source_profiles if profile_engine(item) != "strata"] or [
                    {key: value for key, value in item.items() if key not in ("engine", "strata")} for item in source_profiles
                ]
                for source_profile in source_profiles:
                    profile = copy.deepcopy(source_profile)
                    profile["id"] = unique_profile_id(source_profile["name"])
                    profile["vision"] = bool(source_profile.get("vision")) and bool(mmproj_path)
                    if not mtp_supported:
                        profile.pop("mtp", None)
                    if no_mmap:
                        profile["no_mmap"] = True
                    profiles.append(profile)
            elif preset and preset["profiles"]:
                for library_profile in preset["profiles"]:
                    if library_profile.get("engine") == "strata" and not raw_strata:
                        continue
                    profile_sampling = dict(sampling)
                    profile_sampling.update(normalize_options(library_profile["sampling"]))
                    profile = {
                        "id": unique_profile_id(library_profile["name"]),
                        "name": library_profile["name"],
                        "mode": library_profile["mode"],
                        "vision": vision,
                        "reasoning": library_profile.get("reasoning", reasoning),
                        "sampling": profile_sampling,
                        "preset_source": "creator-reference" if preset.get("preset_status") == "reference" else "creator-model-card",
                    }
                    profile.update(normalize_options(library_profile.get("generation", {})))
                    for key in ("context", "performance", "extra_args", "engine", "mtp", "strata"):
                        if key in library_profile:
                            profile[key] = copy.deepcopy(library_profile[key])
                    if no_mmap and profile.get("engine") != "strata":
                        profile["no_mmap"] = True
                    profiles.append(profile)
            else:
                profile = {
                    "id": unique_profile_id("default"),
                    "name": profile_name.strip(),
                    "mode": profile_name.strip(),
                    "vision": vision,
                    "reasoning": reasoning,
                    "sampling": sampling,
                }
                if no_mmap:
                    profile["no_mmap"] = True
                profiles.append(profile)

            model = {
                "id": model_id,
                "name": name.strip(),
                "family": family.strip(),
                "model_path": model_path,
                "alias": alias.strip(),
                "quant": quant.strip(),
                "context": context,
                "source": "user",
                "profiles": profiles,
            }
            if mmproj_path:
                model["mmproj_path"] = mmproj_path
            if ple_path:
                model["ple_path"] = ple_path
            if server_build:
                model["server_build"] = server_build
            if raw_strata is not None:
                model["strata"] = copy.deepcopy(raw_strata)
            if card_engine:
                model["engine"] = card_engine
            if mtp_supported:
                model["mtp_supported"] = True
                if mtp_draft_n_max != MTP_DEFAULT_DRAFT_N_MAX:
                    model["mtp_draft_n_max"] = mtp_draft_n_max
            if preset:
                model["preset_library_id"] = preset["id"]
                model["preset_source_url"] = preset["source"]["url"]
                if preset.get("settings_note") and preset["profiles"]:
                    model["settings_note"] = preset["settings_note"]
            elif payload.get("preset_library_id"):
                model["preset_library_id"] = str(payload["preset_library_id"])
                if payload.get("preset_source_url"):
                    model["preset_source_url"] = str(payload["preset_source_url"])
            if copy_source is not None:
                model["profiles_copied_from"] = copy_source["id"]
            updated = copy.deepcopy(self.data)
            updated["models"].append(model)
            self._write_registry(updated)
            first_profile_id = profiles[0]["id"]
            LOGGER.info(
                "Added model: id=%s profiles=%s preset=%s confirmed=%s copied_from=%s engine=%s path=%s",
                model_id, len(profiles), preset["id"] if preset else payload.get("preset_library_id"), preset_confirmed, copy_from_id, card_engine or "llama.cpp", model_path,
            )
            return next(item for item in self.catalog() if item["id"] == first_profile_id)


def is_port_listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.35):
            return True
    except OSError:
        return False


def process_image_path(pid: int) -> str | None:
    if os.name != "nt":
        try:
            return os.readlink(f"/proc/{pid}/exe")
        except OSError:
            return None
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    )
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        size = wintypes.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return None
        return buffer.value
    finally:
        kernel32.CloseHandle(handle)


def same_executable(pid: int, expected_path: str) -> bool:
    actual_path = process_image_path(pid)
    if not actual_path:
        return False
    return os.path.normcase(os.path.abspath(actual_path)) == os.path.normcase(os.path.abspath(expected_path))


def llama_server_process_ids() -> list[int]:
    if os.name != "nt":
        return []

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = (
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        )

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W))
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        return []
    result = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        available = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while available:
            if entry.szExeFile.casefold() == "llama-server.exe":
                result.append(int(entry.th32ProcessID))
            available = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return sorted(set(result))


def listening_ports_by_pid() -> dict[int, list[int]]:
    completed = subprocess.run(
        ["netstat", "-ano", "-p", "TCP"],
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    result: dict[int, set[int]] = {}
    pattern = re.compile(r"^\s*TCP\s+\S+:(\d+)\s+\S+\s+LISTENING\s+(\d+)\s*$", re.IGNORECASE)
    for line in completed.stdout.splitlines():
        match = pattern.match(line)
        if match:
            result.setdefault(int(match.group(2)), set()).add(int(match.group(1)))
    return {pid: sorted(ports) for pid, ports in result.items()}


def process_creation_marker(pid: int) -> int | None:
    if os.name != "nt":
        try:
            return int(Path(f"/proc/{pid}").stat().st_ctime_ns)
        except OSError:
            return None

    class FILETIME(ctypes.Structure):
        _fields_ = (("low", wintypes.DWORD), ("high", wintypes.DWORD))

    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
        ctypes.POINTER(FILETIME),
    )
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        created = FILETIME()
        exited = FILETIME()
        kernel = FILETIME()
        user = FILETIME()
        if not kernel32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return (int(created.high) << 32) | int(created.low)
    finally:
        kernel32.CloseHandle(handle)


def process_identity(pid: int) -> dict | None:
    executable = process_image_path(pid)
    created = process_creation_marker(pid)
    if not executable or created is None:
        return None
    return {"pid": int(pid), "executable": executable, "created": created}


def process_identity_matches(pid: int, expected: dict) -> bool:
    try:
        expected_executable = str(expected["executable"])
        expected_created = int(expected["created"])
    except (KeyError, TypeError, ValueError):
        return False
    return same_executable(pid, expected_executable) and process_creation_marker(pid) == expected_created


def process_exit_code(pid: int) -> int | None:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return None
        except OSError:
            return 0
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return 0
        return None if exit_code.value == 259 else int(exit_code.value)
    finally:
        kernel32.CloseHandle(handle)


class RecoveredProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None

    def poll(self) -> int | None:
        exit_code = process_exit_code(self.pid)
        if exit_code is not None:
            self.returncode = exit_code
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(0.1)
        return int(self.returncode or 0)

    def kill(self) -> None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(self.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            os.kill(self.pid, 9)


class LaunchManager:
    def __init__(self, config: dict, registry: ModelRegistry, on_active_change=None):
        self.config = config
        self.registry = registry
        self.on_active_change = on_active_change
        self.lock = threading.RLock()
        self.process: subprocess.Popen | RecoveredProcess | None = None
        self.log_handle = None
        self.current: dict | None = None
        self.last: dict | None = None
        self._last_discovery = 0.0
        self._last_external_port_check = 0.0
        self._recover_active_session()

    def _notify_active_change(self, active_context: int | None) -> None:
        callback = getattr(self, "on_active_change", None)
        if callback is None:
            return
        try:
            callback(active_context)
        except Exception:
            LOGGER.exception("Active-model change callback failed")

    def server_builds(self) -> list[dict]:
        default_executable = self.config["server"]["executable"]
        builds = [{
            "id": "default",
            "label": "Default (Settings)",
            "executable": default_executable,
            "note": "",
            "only_files": "",
            "available": Path(default_executable).is_file(),
        }]
        for build_id, build in self.config.get("_server_builds", {}).items():
            builds.append({"id": build_id, **build, "available": Path(build["executable"]).is_file()})
        return builds

    def known_executables(self) -> list[str]:
        executables = [build["executable"] for build in self.server_builds()]
        _, strata_python = self.strata_paths()
        if strata_python is not None:
            executables.append(str(strata_python))
        return executables

    def is_known_executable(self, path: str) -> bool:
        if not path:
            return False
        target = os.path.normcase(os.path.abspath(path))
        return any(os.path.normcase(os.path.abspath(item)) == target for item in self.known_executables())

    def executable_for(self, model: dict) -> tuple[str, str]:
        build_id = model.get("server_build") or "default"
        check_build_for_file(self.config.get("_server_builds", {}), build_id, model["model_path"])
        default_executable = self.config["server"]["executable"]
        if build_id == "default":
            return "default", default_executable
        build = self.config.get("_server_builds", {}).get(build_id)
        if not build:
            raise ValueError(f"Unknown llama.cpp build '{build_id}' configured for {model['name']}")
        executable = build["executable"]
        if not Path(executable).is_file():
            raise FileNotFoundError(f"llama.cpp build '{build['label']}' executable not found: {executable}")
        return build_id, executable

    def _clear_active_session(self) -> None:
        ACTIVE_MODEL_PATH.unlink(missing_ok=True)

    def _persist_active_session(self) -> None:
        if not self.current:
            self._clear_active_session()
            return
        payload = {
            "version": 1,
            "server_port": int(self.config["server"]["port"]),
            "executable": (self.current or {}).get("executable") or self.config["server"]["executable"],
            "current": self.current,
        }
        temp_path = ACTIVE_MODEL_PATH.with_suffix(".json.tmp")
        try:
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, ACTIVE_MODEL_PATH)
        except Exception:
            temp_path.unlink(missing_ok=True)
            LOGGER.exception("Unable to persist active model session")

    def _saved_session_engine(self) -> str | None:
        try:
            saved = json.loads(ACTIVE_MODEL_PATH.read_text(encoding="utf-8"))
            return (saved.get("current") or {}).get("engine")
        except (OSError, ValueError, AttributeError):
            return None

    def _recover_active_session(self) -> None:
        if self._saved_session_engine() == "strata":
            # Strata servers are only re-attached by the saved identity (exe, start time, port), never adopted.
            self._recover_managed_session()
        elif self.config.get("llama_mayhem", False):
            self._recover_mayhem_session()
        else:
            self._recover_managed_session()

    def _recover_managed_session(self) -> None:
        if not ACTIVE_MODEL_PATH.is_file():
            return
        try:
            with ACTIVE_MODEL_PATH.open("r", encoding="utf-8") as handle:
                saved = json.load(handle)
            current = saved.get("current")
            if not isinstance(current, dict):
                raise ValueError("missing current process state")
            pid = int(current.get("pid", 0))
            server_port = int(self.config["server"]["port"])
            saved_executable = str(saved.get("executable", ""))
            identity = {
                "executable": current.get("process_executable"),
                "created": current.get("process_started_marker"),
            }
            if (
                saved.get("version") != 1
                or int(saved.get("server_port", -1)) != server_port
                or not self.is_known_executable(saved_executable)
                or not current.get("owned")
                or int(current.get("port", -1)) != server_port
                or pid not in listener_pids(server_port)
                or not process_identity_matches(pid, identity)
            ):
                raise ValueError("saved process identity no longer matches the configured listener")
            current["recovered"] = True
            self.process = RecoveredProcess(pid)
            self.current = current
            self._persist_active_session()
            LOGGER.info("Recovered managed %s: profile=%s pid=%s", "Strata server" if current.get("engine") == "strata" else "llama-server", current.get("id"), pid)
            self._notify_active_change((current.get("resolved_options") or {}).get("context"))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            LOGGER.warning("Discarding stale or unverifiable active-model state")
            self.process = None
            self.current = None
            self._clear_active_session()

    def _restore_mayhem_process(self, current: dict, pid: int, source: str, *, owned: bool = False) -> bool:
        profile_id = current.get("id")
        alias = current.get("alias")
        if profile_id is not None:
            try:
                model, _ = self.registry.resolve(profile_id)
                alias = alias or model.get("alias")
            except KeyError:
                return False
        restored = dict(current)
        restored.pop("status", None)
        if alias:
            restored["alias"] = alias
        restored["pid"] = pid
        restored["started_epoch"] = float(restored.get("started_epoch", time.time()))
        restored.setdefault(
            "started_at",
            datetime.fromtimestamp(restored["started_epoch"], timezone.utc).isoformat(),
        )
        restored.setdefault("custom_options", {})
        restored.setdefault("resolved_options", {})
        restored.setdefault("process_executable", process_image_path(pid))
        restored.setdefault("process_started_marker", process_creation_marker(pid))
        restored["owned"] = owned
        restored["recovered"] = True
        self.process = RecoveredProcess(pid)
        self.current = restored
        self._persist_active_session()
        LOGGER.warning(
            "Llama Mayhem adopted llama-server: profile=%s pid=%s source=%s owned=%s",
            profile_id,
            pid,
            source,
            owned,
        )
        self._notify_active_change((restored.get("resolved_options") or {}).get("context"))
        return True

    def _recover_mayhem_session(self) -> None:
        server_port = int(self.config["server"]["port"])
        known_executables = self.known_executables()
        ports_by_pid = listening_ports_by_pid()
        llama_pids = set(llama_server_process_ids())
        verified = {
            pid
            for pid in llama_pids
            if server_port in ports_by_pid.get(pid, []) and any(same_executable(pid, item) for item in known_executables)
        }
        if not llama_pids:
            self._clear_active_session()
            return

        if ACTIVE_MODEL_PATH.is_file():
            try:
                with ACTIVE_MODEL_PATH.open("r", encoding="utf-8") as handle:
                    saved = json.load(handle)
                current = saved.get("current", {})
                pid = int(current.get("pid", 0))
                external = bool(current.get("external"))
                saved_executable = str(saved.get("executable", ""))
                process_valid = pid in llama_pids if external else pid in llama_pids and same_executable(pid, saved_executable)
                identity = {
                    "executable": current.get("process_executable"),
                    "created": current.get("process_started_marker"),
                }
                safely_owned = bool(
                    current.get("owned")
                    and int(current.get("port", -1)) == server_port
                    and pid in listener_pids(server_port)
                    and process_identity_matches(pid, identity)
                )
                if (
                    saved.get("version") == 1
                    and int(saved.get("server_port", -1)) == server_port
                    and self.is_known_executable(saved_executable)
                    and process_valid
                    and self._restore_mayhem_process(current, pid, "state", owned=safely_owned)
                ):
                    return
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                LOGGER.warning("Unable to restore active model session in Llama Mayhem")
            self._clear_active_session()

        launcher_log = LOG_DIR / "web-launcher.log"
        if launcher_log.is_file():
            with launcher_log.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 2_097_152), os.SEEK_SET)
                recent = handle.read().decode("utf-8", errors="replace")
            starts = re.findall(r"Started profile=([^\s]+) pid=(\d+)", recent)
            for profile_id, raw_pid in reversed(starts):
                pid = int(raw_pid)
                if pid not in verified:
                    continue
                try:
                    _, resolved, details = self.build_command(profile_id)
                except (KeyError, FileNotFoundError, ValueError):
                    continue
                if not same_executable(pid, details["executable"]):
                    continue
                model = details["model"]
                profile = details["profile"]
                candidates = sorted(
                    LOG_DIR.glob(f"model-{profile_id}-*.log"),
                    key=lambda item: item.stat().st_ctime,
                    reverse=True,
                )
                log_path = candidates[0] if candidates else None
                timestamp_match = re.search(r"-(\d{8}-\d{6})\.log$", log_path.name) if log_path else None
                started_epoch = (
                    datetime.strptime(timestamp_match.group(1), "%Y%m%d-%H%M%S").timestamp()
                    if timestamp_match
                    else log_path.stat().st_ctime
                    if log_path
                    else time.time()
                )
                current = {
                    "id": profile_id,
                    "model_id": model["id"],
                    "alias": model["alias"],
                    "name": f"{model['name']} — {profile['name']}",
                    "group": model["name"],
                    "mode": profile["mode"],
                    "vision": resolved["vision"],
                    "pid": pid,
                    "port": server_port,
                    "process_executable": details["executable"],
                    "server_build": details["server_build"],
                    "executable": details["executable"],
                    "started_at": datetime.fromtimestamp(started_epoch, timezone.utc).isoformat(),
                    "started_epoch": started_epoch,
                    "log_file": str(log_path) if log_path else None,
                    "custom_options": {},
                    "resolved_options": resolved,
                }
                if self._restore_mayhem_process(current, pid, "launch-log"):
                    return

        candidates = sorted(
            llama_pids,
            key=lambda pid: (
                server_port not in ports_by_pid.get(pid, []),
                not bool(ports_by_pid.get(pid)),
                pid,
            ),
        )
        pid = candidates[0]
        ports = ports_by_pid.get(pid, [])
        detected_port = server_port if server_port in ports else ports[0] if ports else None
        mode = f"Detected external process · port {detected_port}" if detected_port else "Detected external process · not listening"
        self._restore_mayhem_process(
            {
                "id": None,
                "model_id": None,
                "name": "External llama-server",
                "group": "External",
                "mode": mode,
                "vision": False,
                "pid": pid,
                "port": detected_port,
                "external": True,
                "process_executable": process_image_path(pid),
                "started_at": utc_now(),
                "started_epoch": time.time(),
                "log_file": None,
                "custom_options": {},
                "resolved_options": {},
            },
            pid,
            "process-scan",
        )

    def _refresh_locked(self) -> None:
        if self.process is None:
            return
        return_code = self.process.poll()
        if return_code is None:
            return
        finished = dict(self.current or {})
        finished.update(status="exited", return_code=return_code, finished_at=utc_now())
        self.last = finished
        LOGGER.info("Model process exited: profile=%s pid=%s code=%s", finished.get("id"), finished.get("pid"), return_code)
        self._close_log_locked()
        self.process = None
        self.current = None
        self._clear_active_session()
        self._notify_active_change(None)

    def _refresh_external_port_locked(self) -> None:
        if not self.config.get("llama_mayhem", False) or not self.current or not self.current.get("external"):
            return
        now = time.monotonic()
        if now - self._last_external_port_check < 2.0:
            return
        self._last_external_port_check = now
        ports = listening_ports_by_pid().get(int(self.current["pid"]), [])
        server_port = int(self.config["server"]["port"])
        detected_port = server_port if server_port in ports else ports[0] if ports else None
        if detected_port == self.current.get("port"):
            return
        self.current["port"] = detected_port
        self.current["mode"] = (
            f"Detected external process · port {detected_port}"
            if detected_port
            else "Detected external process · not listening"
        )
        self._persist_active_session()

    def set_llama_mayhem(self, enabled: bool) -> None:
        with self.lock:
            self.config["llama_mayhem"] = bool(enabled)
            if not enabled and self.current and not self.current.get("owned"):
                LOGGER.info("Llama Mayhem disabled; detaching unowned llama-server pid=%s", self.current.get("pid"))
                self._close_log_locked()
                self.process = None
                self.current = None
                self._clear_active_session()
            elif enabled and self.process is None:
                self._last_discovery = 0.0


    def _close_log_locked(self) -> None:
        if self.log_handle is not None:
            try:
                self.log_handle.flush()
                self.log_handle.close()
            finally:
                self.log_handle = None

    def status(self) -> dict:
        with self.lock:
            self._refresh_locked()
            now = time.monotonic()
            if self.config.get("llama_mayhem", False) and self.process is None and now - self._last_discovery >= 2.0:
                self._last_discovery = now
                self._recover_mayhem_session()
            self._refresh_external_port_locked()
            if self.process is None:
                return {"status": "idle", "last": self.last}
            result = dict(self.current or {})
            result["status"] = "running"
            result["elapsed_seconds"] = max(0, int(time.time() - result["started_epoch"]))
            result.pop("started_epoch", None)
            return result

    def strata_paths(self) -> tuple[Path | None, Path | None]:
        """(control folder, its bundled python.exe) of the Strata install, or (None, None) when not configured."""
        raw = (self.config.get("strata") or {}).get("control_dir")
        if not raw:
            return None, None
        control = Path(raw)
        return control, control / "python" / "python.exe"

    def _build_strata_command(self, model: dict, profile: dict, options: dict) -> tuple[list[str], dict, dict]:
        """The Strata server command and its run config (written to disk by launch()). Mirrors the run config
        `strata launch` writes for a Qwen 4 GGUF build: --native/--native-dense-gguf = trunk view, --ple-gguf = n-gram
        table, the pack and the MTP drafter runtime; sampling and thinking become the server's request defaults."""
        strata = model["strata"]
        tuning = strata_options(profile)
        control, python_exe = self.strata_paths()
        if python_exe is None:
            raise FileNotFoundError("Strata is not configured: set strata.control_dir in config.json to Strata's control folder")
        if not python_exe.is_file():
            raise FileNotFoundError(f"Strata is not installed where config.json says: {python_exe}")
        vision = options.get("vision", profile["vision"])
        mtp = options.get("mtp", profile.get("mtp", False))
        if mtp and not strata.get("mtp_path"):
            raise ValueError(f"{model['name']} has no Strata MTP drafter; MTP cannot be enabled")
        context = options.get("context", profile.get("context", model["context"]))
        sampling = dict(profile["sampling"])
        for key in SAMPLING_KEYS:
            if key in options:
                sampling[key] = options[key]
        generation = generation_defaults(profile)
        for key in GENERATION_KEYS:
            if key in options:
                generation[key] = options[key]
        trunk = strata["trunk_path"]
        for label, path in (("Strata trunk view", trunk), ("N-gram / PLE shard", model.get("ple_path") or "")):
            if path and not Path(path).is_file():
                raise FileNotFoundError(f"{label} not found: {path}")
        if vision and not Path(model.get("mmproj_path", "")).is_file():
            raise FileNotFoundError(f"Projector not found: {model.get('mmproj_path')}")

        args = ["--pack", strata["pack_path"], "--native", trunk, "--native-dense-gguf", trunk]
        if model.get("ple_path"):
            args += ["--ple-gguf", model["ple_path"]]
        if strata.get("expert_profile"):
            args += ["--expert-profile", strata["expert_profile"]]
        args += [
            "--expert-cache", str(tuning["expert_cache"]),
            "--prefill", str(tuning["prefill"]),
            "--kv", tuning["kv"],
            "--max-context", str(context),
            "--kv-resident", str(min(int(tuning["kv_resident"]), int(context))),
            "--vram-reserve-mib", str(tuning["vram_reserve_mib"]),
        ]
        if vision:
            args.append("--vision")
        thinking_on = generation["reasoning"] != "off"
        run_config = {
            "exe": STRATA_ENGINE_REFERENCE,
            "args": args,
            "cwd": str(control),
            "tokenizer": str(Path(strata["pack_path"]) / "tokenizer"),
            "model_name": strata.get("model_name") or model["id"],
            "aliases": [model["alias"]],
            "arch": STRATA_ARCH,
            "gpu": 0,
            "thinking": "on" if thinking_on else "off",
            "effort": tuning["effort"] if thinking_on else "off",
            # Strata's request defaults (serve/server_parts/http_api.py sampling_defaults_from_config). Values it
            # would refuse are left out (top_k 0 = off, top_k > 64, top_p 0, negative presence), so its own default applies.
            "sampling": {
                "temperature": sampling["temperature"],
                "min_p": sampling["min_p"],
                **({"top_p": sampling["top_p"]} if 0 < sampling["top_p"] <= 1 else {}),
                **({"top_k": int(sampling["top_k"])} if 1 <= int(sampling["top_k"]) <= 64 else {}),
                **({"presence_penalty": sampling["presence_penalty"]} if sampling["presence_penalty"] >= 0 else {}),
                **({"repetition_penalty": sampling["repeat_penalty"]} if sampling["repeat_penalty"] > 0 else {}),
            },
        }
        if generation["reasoning_budget"] > 0:
            run_config["reasoning_budget_tokens"] = generation["reasoning_budget"]
        if mtp:
            run_config.update(qwen4_mtp=strata["mtp_path"], qwen4_mtp_mode="on", qwen4_mtp_spec=int(strata.get("mtp_spec", STRATA_DEFAULT_MTP_SPEC)))
        if vision:
            run_config["vision"] = {"mmproj": model["mmproj_path"], "model": trunk, "gpu": False, "max_tokens": 300, "threads": 6}
            vision_exe = self._strata_vision_exe()
            if vision_exe:
                run_config["vision"]["exe"] = vision_exe
        server = self.config["server"]
        command = [
            str(python_exe), "-m", "serve.server", "--engine", "strata", "--config", "<run config>",
            "--host", server["host"], "--port", str(server["port"]), "--parallel", "1", "--no-api-key",
        ]
        resolved = {
            "vision": vision, "mtp": mtp, "context": context, **sampling, "generation": generation,
            "performance": performance_defaults(server), "engine": "strata", "strata": tuning,
        }
        return command, resolved, {
            "model": model,
            "profile": profile,
            "custom": options,
            "server_build": "strata",
            "executable": str(python_exe),
            "engine": "strata",
            "working_directory": str(control),
            "strata_config": run_config,
        }

    @staticmethod
    def _strata_vision_exe() -> str | None:
        """The newest installed strata-vision.exe of the q4_lite engine shape (the run config names it by path)."""
        root = Path(os.environ.get("LOCALAPPDATA", "")) / "Strata" / "components" / "shapes" / "q4_lite" / "engine"
        found = sorted(root.glob("*/strata-vision.exe"), key=lambda item: item.stat().st_mtime, reverse=True) if root.is_dir() else []
        return str(found[0]) if found else None

    def build_command(self, profile_id: str, custom_options=None) -> tuple[list[str], dict, dict]:
        model, profile = self.registry.resolve(profile_id)
        options = normalize_options(custom_options)
        if profile_engine(profile) == "strata":
            return self._build_strata_command(model, profile, options)
        vision = options.get("vision", profile["vision"])
        mtp = options.get("mtp", profile.get("mtp", False))
        if mtp and not model.get("mtp_supported"):
            raise ValueError(f"{model['name']} has no MTP head; MTP speculative decoding cannot be enabled")
        context = options.get("context", profile.get("context", model["context"]))
        sampling = dict(profile["sampling"])
        for key in SAMPLING_KEYS:
            if key in options:
                sampling[key] = options[key]
        generation = generation_defaults(profile)
        for key in GENERATION_KEYS:
            if key in options:
                generation[key] = options[key]

        model_path = Path(model["model_path"])
        if not model_path.is_file():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if vision:
            mmproj = Path(model.get("mmproj_path", ""))
            if not mmproj.is_file():
                raise FileNotFoundError(f"Projector not found: {mmproj}")
        ple_path = model.get("ple_path") or ""
        if ple_path:
            ple_file = Path(ple_path)
            if not ple_file.is_file():
                raise FileNotFoundError(f"N-gram / PLE shard not found: {ple_file}")

        server = self.config["server"]
        performance = performance_defaults(server)
        performance.update(profile.get("performance", {}))
        for key in performance:
            if key in options:
                performance[key] = options[key]
        if performance["ubatch_size"] > performance["batch_size"]:
            raise ValueError("ubatch_size cannot be greater than batch_size")
        server_build, executable = self.executable_for(model)
        command = [executable, "--model", str(model_path)]
        if vision:
            command.extend(("--mmproj", model["mmproj_path"]))
        extra_command_args = [
            *server.get("extra_args", []),
            *model.get("extra_args", []),
            *profile.get("extra_args", []),
        ]
        if ple_path and "--ple" not in extra_command_args:
            command.extend(("--ple", ple_path))
        command.extend((
            "--alias", model["alias"],
            "--host", server["host"],
            "--port", str(server["port"]),
            "-c", str(context),
        ))
        if server["device"].casefold() != "auto":
            command.extend(("--device", server["device"]))
        command.extend((
            "-ngl", str(performance["gpu_layers"]),
            "--fit", performance["fit"],
            "--fit-target", str(performance["fit_target"]),
            "--flash-attn", performance["flash_attention"],
            "--cache-type-k", performance["cache_type_k"],
            "--cache-type-v", performance["cache_type_v"],
            "--parallel", str(performance["parallel"]),
            "--batch-size", str(performance["batch_size"]),
            "--ubatch-size", str(performance["ubatch_size"]),
            "--temp", render_number(sampling["temperature"]),
            "--top-p", render_number(sampling["top_p"]),
            "--top-k", render_number(sampling["top_k"]),
            "--min-p", render_number(sampling["min_p"]),
            "--presence-penalty", render_number(sampling["presence_penalty"]),
            "--repeat-penalty", render_number(sampling["repeat_penalty"]),
            "--predict", str(generation["n_predict"]),
            "--reasoning", generation["reasoning"],
            "--reasoning-budget", str(generation["reasoning_budget"]),
            "--timeout", str(server["timeout"]),
        ))
        if generation["reasoning_preserve"] == "on":
            command.append("--reasoning-preserve")
        elif generation["reasoning_preserve"] == "off":
            command.append("--no-reasoning-preserve")
        if profile.get("no_mmap"):
            command.extend(no_mmap_args(executable))
        if mtp:
            command.extend((
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(model.get("mtp_draft_n_max", MTP_DEFAULT_DRAFT_N_MAX)),
            ))
        command.extend(server.get("extra_args", []))
        command.extend(model.get("extra_args", []))
        command.extend(profile.get("extra_args", []))
        resolved = {"vision": vision, "mtp": mtp, "context": context, **sampling, "generation": generation, "performance": performance}
        return command, resolved, {
            "model": model,
            "profile": profile,
            "custom": options,
            "server_build": server_build,
            "executable": executable,
        }

    def launch(self, profile_id: str, custom_options=None) -> dict:
        with self.lock:
            self._refresh_locked()
            if self.process is not None:
                raise RuntimeError(f"{self.current['name']} is already running")
            server_port = int(self.config["server"]["port"])
            if is_port_listening(server_port):
                raise RuntimeError(f"Port {server_port} is already in use")
            _, strata_python = self.strata_paths()
            outside_port = int((self.config.get("strata") or {}).get("outside_port", STRATA_DEFAULT_OUTSIDE_PORT))
            if strata_python is not None and is_port_listening(outside_port):
                if any(same_executable(pid, str(strata_python)) for pid in listener_pids(outside_port)):
                    raise RuntimeError(
                        f"Strata is already serving a model on port {outside_port}, started outside Launchpad "
                        "(Strata's own launcher or app). Stop it first: both need most of the VRAM."
                    )

            command, resolved, details = self.build_command(profile_id, custom_options)
            model = details["model"]
            profile = details["profile"]
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            log_path = LOG_DIR / f"model-{profile_id}-{timestamp}.log"
            self.log_handle = log_path.open("ab", buffering=0)
            environment = os.environ.copy()
            environment.update(self.config.get("environment", {}))
            environment.update(model.get("environment", {}))
            engine = details.get("engine", "llama.cpp")
            working_directory = details.get("working_directory") or str(Path(details["executable"]).parent)
            engine_detail = f"llama.cpp build: {details['server_build']}\n"
            if engine == "strata":
                run_config = dict(details["strata_config"])
                run_config["log"] = str(log_path)        # the engine appends its own output to the same log
                config_dir = LOG_DIR / "strata-runs"
                config_dir.mkdir(parents=True, exist_ok=True)
                config_path = config_dir / f"{profile_id}-{timestamp}.json"
                config_path.write_text(json.dumps(run_config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                command = [str(config_path) if item == "<run config>" else item for item in command]
                environment["PYTHONNOUSERSITE"] = "1"
                engine_detail = (
                    "Engine: Strata\n"
                    f"Run config: {config_path}\n"
                    f"Engine arguments: {subprocess.list2cmdline(run_config['args'])}\n"
                    f"MTP drafter: {run_config.get('qwen4_mtp') or 'off'}\n"
                )
            display_command = subprocess.list2cmdline(command)
            argument_lines = "\n".join(
                f"  [{index:02d}] {subprocess.list2cmdline([argument])}"
                for index, argument in enumerate(command[1:], start=1)
            )
            server_label = "Strata server" if engine == "strata" else "llama-server"
            launch_header = (
                "=== Launchpad launch details ===\n"
                f"Profile: {model['name']} - {profile['name']}\n"
                f"{engine_detail}"
                f"Working directory: {working_directory}\n"
                f"Command: {display_command}\n"
                f"Arguments passed to {server_label}:\n"
                f"{argument_lines}\n"
                f"=== {server_label} output ===\n"
            )
            self.log_handle.write(launch_header.encode("utf-8", errors="replace"))
            creation_flags = 0
            if os.name == "nt":
                creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            try:
                process = subprocess.Popen(
                    command,
                    cwd=working_directory,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=self.log_handle,
                    stderr=subprocess.STDOUT,
                    creationflags=creation_flags,
                )
            except Exception:
                self._close_log_locked()
                raise

            self.process = process
            self.current = {
                "id": profile_id,
                "model_id": model["id"],
                "alias": model["alias"],
                "name": f"{model['name']} — {profile['name']}",
                "group": model["name"],
                "mode": profile["mode"],
                "vision": resolved["vision"],
                "pid": process.pid,
                "process_executable": details["executable"],
                "process_started_marker": process_creation_marker(process.pid),
                "server_build": details["server_build"],
                "executable": details["executable"],
                "port": server_port,
                "started_at": utc_now(),
                "started_epoch": time.time(),
                "log_file": str(log_path),
                "custom_options": details["custom"],
                "resolved_options": resolved,
                "engine": engine,
                "owned": True,
                "recovered": False,
            }
            self._persist_active_session()
            LOGGER.info("Started profile=%s pid=%s command=%r", profile_id, process.pid, command)
            self._notify_active_change(resolved["context"])
            return self.status()

    def stop(self) -> dict:
        with self.lock:
            self._refresh_locked()
            if self.process is None:
                raise RuntimeError("No model is running")
            process = self.process
            current = dict(self.current or {})
            llama_mayhem = bool(self.config.get("llama_mayhem", False))
            if not llama_mayhem and not current.get("owned"):
                raise RuntimeError("Refusing to stop a process that was not started by this Launchpad instance")
            if process is None or not isinstance(getattr(process, "pid", None), int):
                raise RuntimeError("Refusing to stop an invalid process record")
            expected_executable = current.get("process_executable")
            if not llama_mayhem and os.name == "nt" and (
                not isinstance(expected_executable, str)
                or not same_executable(process.pid, expected_executable)
            ):
                raise RuntimeError("Refusing to stop the process because its executable identity could not be verified")
            if not llama_mayhem and current.get("recovered") and process_creation_marker(process.pid) != current.get("process_started_marker"):
                raise RuntimeError("Refusing to stop the recovered process because its start identity no longer matches")
            LOGGER.warning(
                "Stopping profile=%s pid=%s llama_mayhem=%s owned=%s",
                current.get("id"),
                process.pid,
                llama_mayhem,
                current.get("owned"),
            )
            if os.name == "nt":
                result = subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if result.returncode not in (0, 128):
                    raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Unable to stop process")
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            current.update(status="stopped", return_code=process.returncode, finished_at=utc_now())
            self.last = current
            self._close_log_locked()
            self.process = None
            self.current = None
            self._clear_active_session()
            self._notify_active_change(None)
            return {"status": "idle", "last": self.last}

    def restart_current(self, options_override: dict | None = None) -> dict:
        with self.lock:
            self._refresh_locked()
            if self.process is None or not self.current:
                raise RuntimeError("No model is running")
            if self.current.get("external") or not self.current.get("id"):
                raise RuntimeError("Cannot restart an externally launched llama-server; stop it and launch a Launchpad profile instead")
            profile_id = str(self.current["id"])
            custom_options = (
                copy.deepcopy(self.current.get("custom_options") or {})
                if options_override is None
                else copy.deepcopy(options_override)
            )
            LOGGER.info("Restarting profile=%s", profile_id)
            self.stop()
            server_port = int(self.config["server"]["port"])
            for _ in range(12):
                if not is_port_listening(server_port):
                    break
                time.sleep(0.25)
            return self.launch(profile_id, custom_options)

    def recent_log(self, line_count: int) -> dict:
        with self.lock:
            self._refresh_locked()
            source = self.current or self.last
            if not source or not source.get("log_file"):
                return {"log": "", "file": None}
            path = Path(source["log_file"])
        if not path.is_file():
            return {"log": "", "file": str(path)}
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 262_144), os.SEEK_SET)
            content = handle.read().decode("utf-8", errors="replace")
        return {"log": "\n".join(content.splitlines()[-line_count:]), "file": str(path)}


class LauncherHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, config: dict, registry: ModelRegistry, manager: LaunchManager, token: str):
        super().__init__(address, handler)
        self.config = config
        self.registry = registry
        self.manager = manager
        self.token = token
        self.settings_lock = threading.RLock()
        self.service_lock = threading.RLock()
        self.file_picker_lock = threading.Lock()
        self.updater = github_updater.Updater(APP_DIR)


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "LocalModelLaunchpad/2.0"

    def log_message(self, fmt: str, *args) -> None:
        LOGGER.info("%s %s", self.client_address[0], fmt % args)

    def _client_allowed(self) -> bool:
        try:
            address = ipaddress.ip_address(self.client_address[0])
            if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
                address = address.ipv4_mapped
            return any(address in network for network in self.server.config["_networks"])
        except ValueError:
            return False

    def _client_is_local_machine(self) -> bool:
        try:
            connection_local_address = self.connection.getsockname()[0]
        except OSError:
            connection_local_address = ""
        return is_local_machine_address(self.client_address[0], connection_local_address)

    def _security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; "
            "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )

    def _send_bytes(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self._security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, value: dict | list) -> None:
        self._send_bytes(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _authorize(self) -> bool:
        if not self._client_allowed():
            LOGGER.warning("Rejected request from %s", self.client_address[0])
            self._error(HTTPStatus.FORBIDDEN, "This address is not permitted")
            return False
        authentication = self.server.config["authentication"]
        if not authentication["enabled"]:
            return True
        header = self.headers.get("Authorization", "")
        try:
            scheme, supplied = header.split(" ", 1)
            if scheme.casefold() != "basic":
                raise ValueError
            decoded = base64.b64decode(supplied, validate=True).decode("utf-8")
            username, password = decoded.split(":", 1)
        except (binascii.Error, UnicodeDecodeError, ValueError):
            username, password = "", ""
        if hmac.compare_digest(username, authentication["username"]) and password_matches(
            password, authentication["password_hash"]
        ):
            return True
        LOGGER.warning("Rejected unauthenticated request from %s", self.client_address[0])
        payload = json.dumps({"error": "Authentication required"}).encode("utf-8")
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self._security_headers()
        self.send_header("WWW-Authenticate", 'Basic realm="Local Model Launchpad", charset="UTF-8"')
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        return False

    def _check_token(self) -> bool:
        supplied = self.headers.get("X-Launcher-Token", "")
        if supplied and hmac.compare_digest(supplied, self.server.token):
            return True
        self._error(HTTPStatus.FORBIDDEN, "Invalid request token")
        return False

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length < 0 or length > 32768:
            raise ValueError("Request body is too large")
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ValueError("Content-Type must be application/json")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("JSON body must be an object")
        return value

    def do_GET(self) -> None:
        if not self._authorize():
            return
        parsed = urlparse(self.path)
        route = parsed.path
        if route == "/api/session":
            self._json(HTTPStatus.OK, {
                "token": self.server.token,
                "allowed_networks": self.server.config["allowed_networks"],
                "model_port": self.server.config["server"]["port"],
                "openwebui_enabled": self.server.config["openwebui_enabled"],
                "openwebui_url": self.server.config["openwebui_url"],
                "openterminal_url": self.server.config["openterminal_url"],
                "librechat_url": self.server.config["librechat_url"],
                "vane_enabled": self.server.config["vane_enabled"],
                "vane_url": self.server.config["vane_url"],
                "has_custom_services": bool(self.server.config.get("_custom_services")),
                "goose_available": bool(resolve_goose_app(self.server.config.get("_goose"))),
                "swampnet_available": bool(resolve_swampnet_app(self.server.config.get("_swampnet"))),
                "opencode_available": bool(
                    (self.server.config.get("_opencode") or {}).get("app")
                    and resolve_opencode_app(self.server.config["_opencode"]["app"])
                ),
                "performance_defaults": performance_defaults(self.server.config["server"]),
                "server_builds": [
                    {key: build[key] for key in ("id", "label", "note", "only_files", "available")}
                    for build in self.server.manager.server_builds()
                ],
                "cache_types": CACHE_TYPES,
                "self_contained": True,
                "version": app_version.VERSION,
                "strata_configured": bool(self.server.manager.strata_paths()[0]),
                "local_file_picker": os.name == "nt" and self._client_is_local_machine(),
            })
            return
        if route == "/api/update":
            self._json(HTTPStatus.OK, self.server.updater.info())
            return
        if route == "/api/wizard/state":
            hardware = detect_hardware_profile(self.server.config["server"]["executable"])
            gpus = hardware.get("gpus") or []
            has_nvidia = any("nvidia" in str(g).lower() or "rtx" in str(g).lower() or "gtx" in str(g).lower() or "cuda" in str(g).lower() for g in gpus)
            disk = setup_wizard.detect_disk_space(registered_model_directory(self.server.registry))
            picks = setup_wizard.recommend_hardware_picks(
                hardware.get("vram_total_mib"),
                hardware.get("ram_total_mib"),
                has_nvidia=has_nvidia,
                disk_free_gib=disk.get("free_gib"),
            )
            configured_strata = str((self.server.config.get("strata") or {}).get("control_dir") or "")
            strata_info = setup_wizard.detect_strata_install(configured_strata)
            existing_paths = {
                str(m.get("model_path") or "")
                for m in self.server.registry.data.get("models", [])
                if m.get("model_path")
            }
            strata_models = setup_wizard.discover_strata_installed_models(existing_model_paths=existing_paths)
            self._json(HTTPStatus.OK, {
                "hardware": {**hardware, "has_nvidia": has_nvidia},
                "disk": disk,
                "recommendations": picks,
                "strata": strata_info,
                "strata_configured": bool(self.server.manager.strata_paths()[0]),
                "strata_models": strata_models,
                "existing_model_count": len(self.server.registry.data.get("models", [])),
                "server_builds": [
                    {key: build[key] for key in ("id", "label", "note", "only_files", "available")}
                    for build in self.server.manager.server_builds()
                ],
            })
            return
        if route == "/api/settings":
            self._json(HTTPStatus.OK, {
                "openwebui_enabled": self.server.config["openwebui_enabled"],
                "openwebui_root": self.server.config["openwebui_root"],
                "openwebui_url": self.server.config["openwebui_url"],
                "openterminal_url": self.server.config["openterminal_url"],
                "librechat_root": self.server.config["librechat_root"],
                "librechat_url": self.server.config["librechat_url"],
                "vane_enabled": self.server.config["vane_enabled"],
                "vane_url": self.server.config["vane_url"],
                "llama_server_executable": self.server.config["server"]["executable"],
                "llama_mayhem": self.server.config["llama_mayhem"],
                "opencode_sync": self.server.config.get("opencode_sync", False),
                "opencode_config_path": self.server.config.get("opencode_config_path", ""),
                "opencode_app_path": self.server.config.get("opencode_app_path", ""),
                "settings_file": str(SETTINGS_PATH),
            })
            return
        if route == "/api/services":
            self._json(HTTPStatus.OK, service_status(self.server.config, parallel=True))
            return
        if route == "/api/resources":
            self._json(HTTPStatus.OK, system_resources())
            return
        if route == "/api/advisor":
            query = parse_qs(parsed.query)
            try:
                params_b = float(query.get("params_b", ["9.0"])[0])
                raw_active = (query.get("active_params_b", [""])[0] or "").strip()
                active_params_b = float(raw_active) if raw_active else None
                context_tokens = int(query.get("context", ["32768"])[0])
            except ValueError:
                self._error(HTTPStatus.BAD_REQUEST, "Advisor parameters must be numeric")
                return
            hardware = detect_hardware_profile(self.server.config["server"]["executable"])
            recommendations = recommend_quants_for_system(
                hardware.get("vram_total_mib"),
                hardware.get("ram_total_mib"),
                params_b=params_b,
                active_params_b=active_params_b,
                context_tokens=context_tokens,
            )
            self._json(HTTPStatus.OK, {
                "hardware": hardware,
                "recommendations": recommendations,
                "guide": sourcing_guide_payload(),
            })
            return
        if route == "/api/inspect-gguf":
            query = parse_qs(parsed.query)
            model_path = query.get("model_path", [""])[0].strip()
            mmproj_path = query.get("mmproj_path", [""])[0].strip()
            ple_path = query.get("ple_path", [""])[0].strip()
            if not model_path or len(model_path) > 1000 or len(mmproj_path) > 1000 or len(ple_path) > 1000:
                self._error(HTTPStatus.BAD_REQUEST, "A valid model_path is required")
                return
            resources = system_resources()
            ram = resources.get("ram")
            vram = resources.get("vram")
            if vram is None:
                hardware = detect_hardware_profile(self.server.config["server"]["executable"])
            else:
                hardware = {
                    "ram_total_mib": ram["total_mib"] if ram else None,
                    "vram_total_mib": vram["total_mib"],
                }
            try:
                inspection = inspect_gguf_target(model_path, mmproj_path, ple_path, hardware=hardware)
            except FileNotFoundError as exc:
                self._error(HTTPStatus.NOT_FOUND, str(exc))
                return
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))
                return
            self._json(HTTPStatus.OK, inspection)
            return
        if route == "/api/preset-library/match":
            query = parse_qs(parsed.query)
            model_path = query.get("model_path", [""])[0].strip()
            name = query.get("name", [""])[0].strip()
            mmproj_path = query.get("mmproj_path", [""])[0].strip()
            if not model_path or len(model_path) > 1000 or len(mmproj_path) > 1000 or len(name) > 100:
                self._error(HTTPStatus.BAD_REQUEST, "A valid model_path is required")
                return
            library = self.server.registry.preset_library
            identity_names = gguf_identity_names(model_path)
            match = library.public_match(model_path, name, mmproj_path)
            self._json(HTTPStatus.OK, {
                "match": match,
                # Only suggested when no strict pattern matched; the UI asks before applying any of these.
                "possible": [] if match else library.possible_matches(model_path, identity_names),
                "cards": self.server.registry.similar_cards(model_path, identity_names),
                "identity_names": identity_names,
            })
            return
        if route == "/api/catalog":
            self._json(HTTPStatus.OK, self.server.registry.catalog())
            return
        if route == "/api/status":
            self._json(HTTPStatus.OK, self.server.manager.status())
            return
        if route == "/api/log":
            try:
                requested = int(parse_qs(parsed.query).get("lines", ["160"])[0])
            except ValueError:
                requested = 160
            self._json(HTTPStatus.OK, self.server.manager.recent_log(max(20, min(requested, 400))))
            return
        static_files = {
            "/": (STATIC_DIR / "index.html", "text/html; charset=utf-8"),
            "/settings": (STATIC_DIR / "settings.html", "text/html; charset=utf-8"),
            "/settings/": (STATIC_DIR / "settings.html", "text/html; charset=utf-8"),
            "/styles.css": (STATIC_DIR / "styles.css", "text/css; charset=utf-8"),
            "/app.js": (STATIC_DIR / "app.js", "text/javascript; charset=utf-8"),
            "/settings.js": (STATIC_DIR / "settings.js", "text/javascript; charset=utf-8"),
            "/favicon.svg": (STATIC_DIR / "favicon.svg", "image/svg+xml"),
            "/favicon-launchpad.svg": (STATIC_DIR / "favicon.svg", "image/svg+xml"),
        }
        item = static_files.get(route)
        if item is None or not item[0].is_file():
            self._error(HTTPStatus.NOT_FOUND, "Not found")
            return
        self._send_bytes(HTTPStatus.OK, item[0].read_bytes(), item[1])

    def do_POST(self) -> None:
        if not self._authorize() or not self._check_token():
            return
        route = urlparse(self.path).path
        try:
            body = self._read_json()
            service_match = re.fullmatch(r"/api/services/([a-z0-9][a-z0-9_-]{0,47})/(start|stop|restart)", route)
            if service_match:
                with self.server.service_lock:
                    item = control_service(self.server.config, service_match.group(1), service_match.group(2))
                self._json(HTTPStatus.ACCEPTED, item)
                return
            app_match = re.fullmatch(r"/api/apps/(goose|opencode|swampnet)/open", route)
            if app_match:
                app_id = app_match.group(1)
                app_label = {"goose": "Goose", "opencode": "OpenCode", "swampnet": "Swampnet"}[app_id]
                LOGGER.info("Opening %s from the launcher page (%s)", app_label, self.client_address[0])
                if app_id == "goose":
                    open_goose_app(self.server.config.get("_goose"))
                elif app_id == "swampnet":
                    open_swampnet_app(self.server.config.get("_swampnet"))
                else:
                    open_opencode_app(self.server.config.get("_opencode"))
                self._json(HTTPStatus.ACCEPTED, {"ok": True, "app": app_id})
                return
            if route == "/api/settings":
                openwebui_enabled = body.get("openwebui_enabled")
                if not isinstance(openwebui_enabled, bool):
                    raise ValueError("openwebui_enabled must be true or false")
                vane_enabled = body.get("vane_enabled")
                if not isinstance(vane_enabled, bool):
                    raise ValueError("vane_enabled must be true or false")
                llama_mayhem = body.get("llama_mayhem")
                if not isinstance(llama_mayhem, bool):
                    raise ValueError("llama_mayhem must be true or false")
                opencode_sync = body.get("opencode_sync", self.server.config.get("opencode_sync", False))
                if not isinstance(opencode_sync, bool):
                    raise ValueError("opencode_sync must be true or false")
                opencode_config_path = normalize_optional_path(
                    body.get("opencode_config_path", self.server.config.get("opencode_config_path", "")),
                    "OpenCode config",
                )
                opencode_app_path = normalize_optional_path(
                    body.get("opencode_app_path", self.server.config.get("opencode_app_path", "")),
                    "OpenCode desktop app",
                )
                opencode_parsed = load_opencode_settings(
                    None,
                    {
                        "opencode_sync": opencode_sync,
                        "opencode_config_path": opencode_config_path,
                        "opencode_app_path": opencode_app_path,
                    },
                )
                settings = {
                    "openwebui_enabled": openwebui_enabled,
                    "openwebui_root": normalize_service_root(body.get("openwebui_root"), "OpenWebUI"),
                    "openwebui_url": normalize_service_url(body.get("openwebui_url"), "OpenWebUI"),
                    "openterminal_url": normalize_service_url(body.get("openterminal_url"), "OpenTerminal"),
                    "librechat_root": normalize_service_root(body.get("librechat_root"), "LibreChat"),
                    "librechat_url": normalize_service_url(body.get("librechat_url"), "LibreChat"),
                    "vane_enabled": vane_enabled,
                    "vane_url": normalize_service_url(body.get("vane_url"), "Vane"),
                    "llama_server_executable": validate_server_executable(body.get("llama_server_executable")),
                    "llama_mayhem": llama_mayhem,
                    "opencode_sync": opencode_sync,
                    "opencode_config_path": opencode_config_path,
                    "opencode_app_path": opencode_app_path,
                }
                with self.server.settings_lock:
                    persist_user_settings(settings)
                    self.server.config["openwebui_enabled"] = settings["openwebui_enabled"]
                    self.server.config["openwebui_root"] = settings["openwebui_root"]
                    self.server.config["openwebui_url"] = settings["openwebui_url"]
                    self.server.config["openterminal_url"] = settings["openterminal_url"]
                    self.server.config["librechat_root"] = settings["librechat_root"]
                    self.server.config["librechat_url"] = settings["librechat_url"]
                    self.server.config["vane_enabled"] = settings["vane_enabled"]
                    self.server.config["vane_url"] = settings["vane_url"]
                    self.server.config["server"]["executable"] = settings["llama_server_executable"]
                    self.server.config["opencode_sync"] = settings["opencode_sync"]
                    self.server.config["opencode_config_path"] = settings["opencode_config_path"]
                    self.server.config["opencode_app_path"] = settings["opencode_app_path"]
                    self.server.config["_opencode"] = opencode_parsed
                    self.server.manager.set_llama_mayhem(settings["llama_mayhem"])
                if opencode_parsed and opencode_parsed.get("sync"):
                    try:
                        current_status = self.server.manager.status()
                        active_ctx = (
                            (current_status.get("resolved_options") or {}).get("context")
                            if current_status.get("status") == "running"
                            else None
                        )
                        sync_opencode_config(
                            opencode_parsed,
                            self.server.registry.data.get("models", []),
                            int(self.server.config["server"]["port"]),
                            active_context=active_ctx,
                        )
                    except Exception:
                        LOGGER.exception("OpenCode sync after settings save failed")
                LOGGER.info("Updated user settings: openwebui_enabled=%s openwebui_root=%s openwebui=%s openterminal=%s librechat_root=%s librechat=%s vane_enabled=%s vane=%s executable=%s llama_mayhem=%s opencode_sync=%s", settings["openwebui_enabled"], settings["openwebui_root"], settings["openwebui_url"], settings["openterminal_url"], settings["librechat_root"], settings["librechat_url"], settings["vane_enabled"], settings["vane_url"], settings["llama_server_executable"], settings["llama_mayhem"], settings["opencode_sync"])
                self._json(HTTPStatus.OK, {**settings, "settings_file": str(SETTINGS_PATH)})
                return
            if route == "/api/launch":
                profile_id = body.get("id")
                if not isinstance(profile_id, str):
                    raise ValueError("A profile id is required")
                self._json(HTTPStatus.ACCEPTED, self.server.manager.launch(profile_id, body.get("options")))
                return
            if route == "/api/stop":
                self._json(HTTPStatus.OK, self.server.manager.stop())
                return
            if route == "/api/restart":
                self._json(HTTPStatus.ACCEPTED, self.server.manager.restart_current())
                return
            if route == "/api/file-picker":
                if not self._client_is_local_machine():
                    self._error(HTTPStatus.FORBIDDEN, "The native file picker is available only on the Launchpad computer")
                    return
                kind = body.get("kind")
                if kind not in {"model", "projector", "ple", "folder", "strata_control", "strata_data"}:
                    raise ValueError("kind must be model, projector, ple, folder, strata_control, or strata_data")
                initial_path = body.get("initial_path", "")
                if not isinstance(initial_path, str) or len(initial_path) > 1000:
                    raise ValueError("initial_path is invalid")
                titles = {
                    "model": "Choose model GGUF",
                    "projector": "Choose projector GGUF",
                    "ple": "Choose N-gram / PLE shard GGUF",
                    "folder": "Choose folder with existing GGUF models",
                    "strata_control": "Choose Strata's control folder (contains python and serve)",
                    "strata_data": "Choose Strata data folder (contains Models and packs)",
                }
                with self.server.file_picker_lock:
                    if kind in {"folder", "strata_control", "strata_data"}:
                        path = choose_directory(
                            initial_path,
                            registered_model_directory(self.server.registry),
                            titles[kind],
                        )
                    else:
                        path = choose_gguf_file(
                            initial_path,
                            registered_model_directory(self.server.registry),
                            titles[kind],
                        )
                self._json(HTTPStatus.OK, {"path": path})
                return
            if route == "/api/update/check":
                self._json(HTTPStatus.OK, self.server.updater.check(force=True))
                return
            if route == "/api/update/install":
                if self.server.manager.status()["status"] == "running":
                    raise RuntimeError("Stop the running model before installing a Launchpad update")
                self._json(HTTPStatus.OK, self.server.updater.apply_update())
                return
            if route == "/api/wizard/strata-config":
                control_dir = str(body.get("control_dir") or "").strip()
                with self.server.settings_lock:
                    strata_info = save_strata_control_dir(self.server.config, control_dir)
                existing_paths = {
                    str(m.get("model_path") or "")
                    for m in self.server.registry.data.get("models", [])
                    if m.get("model_path")
                }
                strata_models = setup_wizard.discover_strata_installed_models(existing_model_paths=existing_paths)
                self._json(HTTPStatus.OK, {"strata": strata_info, "strata_models": strata_models})
                return
            if route == "/api/wizard/scan":
                search_path = str(body.get("search_path") or "").strip()
                strata_data_dir = str(body.get("strata_data_dir") or "").strip()
                preferred_model_id = str(body.get("preferred_model_id") or "").strip()
                engine = str(body.get("engine") or "llama.cpp").strip()
                existing_paths = {
                    str(m.get("model_path") or "")
                    for m in self.server.registry.data.get("models", [])
                    if m.get("model_path")
                }
                discovered = setup_wizard.discover_model_files(
                    search_path,
                    strata_data_dir=strata_data_dir,
                    preferred_model_id=preferred_model_id,
                )
                folder_models = []
                if search_path and Path(search_path).is_dir():
                    folder_models = setup_wizard.scan_folder_for_models(search_path, existing_model_paths=existing_paths)
                preset_match = None
                if discovered["model_path"]:
                    preset_match = self.server.registry.preset_library.public_match(
                        discovered["model_path"],
                        discovered["name"],
                        discovered["mmproj_path"],
                    )
                profile_options = setup_wizard.wizard_profile_options(
                    is_qwen4=discovered["is_qwen4"],
                    engine=engine,
                    has_mmproj=bool(discovered["mmproj_path"]),
                    has_strata_files=bool(discovered["strata"]["ready"]),
                )
                self._json(HTTPStatus.OK, {
                    "discovered": discovered,
                    "folder_models": folder_models,
                    "preset_match": preset_match,
                    "profile_options": profile_options,
                })
                return
            if route == "/api/wizard/strata-plan":
                control_dir = str(body.get("control_dir") or (self.server.config.get("strata") or {}).get("control_dir") or "").strip()
                plan = setup_wizard.preview_strata_plan(
                    control_dir,
                    data_dir=str(body.get("data_dir") or ""),
                    model_path=str(body.get("model_path") or ""),
                    family=str(body.get("family") or "qwen4-35b-a3b"),
                    model=str(body.get("model") or "gsq-rco-iq3_xxs"),
                    vision=bool(body.get("vision", False)),
                )
                self._json(HTTPStatus.OK, plan)
                return
            if route == "/api/wizard/strata-prepare":
                if self.server.manager.status()["status"] == "running":
                    raise RuntimeError("Stop the running model before preparing Strata files")
                control_dir = str(body.get("control_dir") or (self.server.config.get("strata") or {}).get("control_dir") or "").strip()
                outside_port = int((self.server.config.get("strata") or {}).get("outside_port", 8091))
                result = setup_wizard.prepare_strata_model(
                    control_dir,
                    data_dir=str(body.get("data_dir") or ""),
                    model_path=str(body.get("model_path") or ""),
                    family=str(body.get("family") or "qwen4-35b-a3b"),
                    model=str(body.get("model") or "gsq-rco-iq3_xxs"),
                    vision=bool(body.get("vision", False)),
                    port=outside_port,
                )
                self._json(HTTPStatus.OK, result)
                return
            if route == "/api/wizard/create":
                model_path = str(body.get("model_path") or "").strip()
                engine = str(body.get("engine") or "llama.cpp").strip()
                control_dir = str(body.get("strata_control_dir") or "").strip()
                if engine == "strata" and control_dir:
                    with self.server.settings_lock:
                        save_strata_control_dir(self.server.config, control_dir)
                builds = self.server.config.get("_server_builds", {})
                requested_build = str(body.get("server_build") or "default").strip() or "default"
                if requested_build == "default" and model_path:
                    # Auto-select matching only_files build or PrismML for ternary files
                    for bid, binfo in builds.items():
                        pat = binfo.get("only_files")
                        if pat and re.search(pat, Path(model_path).name, re.IGNORECASE):
                            requested_build = bid
                            break
                    if requested_build == "default" and re.search(r"ptq1_0|pq2_0", Path(model_path).name, re.IGNORECASE) and "prismml" in builds:
                        requested_build = "prismml"
                if requested_build != "default" and requested_build not in builds:
                    raise ValueError(f"Unknown llama.cpp build: {requested_build}")
                if model_path and engine != "strata":
                    check_build_for_file(builds, requested_build, model_path)
                matched = self.server.registry.preset_library.match(
                    model_path,
                    str(body.get("name") or ""),
                    str(body.get("mmproj_path") or ""),
                ) if model_path else None
                payload = setup_wizard.build_wizard_card_payload(
                    model_path=model_path,
                    engine=engine,
                    name=str(body.get("name") or ""),
                    family=str(body.get("family") or ""),
                    alias=str(body.get("alias") or ""),
                    quant=str(body.get("quant") or ""),
                    ple_path=str(body.get("ple_path") or ""),
                    mmproj_path=str(body.get("mmproj_path") or ""),
                    strata=body.get("strata") if isinstance(body.get("strata"), dict) else None,
                    selected_profiles=body.get("selected_profiles") if isinstance(body.get("selected_profiles"), list) else None,
                    server_build=requested_build,
                    preset_id=matched["id"] if matched else None,
                    preset_profiles=matched["profiles"] if matched else None,
                    preset_source_url=(matched.get("source") or {}).get("url", "") if matched else "",
                    is_moe_offload=bool(body.get("is_moe_offload", False)),
                )
                item = self.server.registry.add_model(payload)
                self._json(HTTPStatus.CREATED, {
                    "model": item,
                    "created_profiles": len(payload["wizard_profiles"]),
                    "catalog": self.server.registry.catalog(),
                })
                return
            if route == "/api/models":
                requested_build = (body.get("server_build") or "default") if isinstance(body, dict) else "default"
                if requested_build != "default" and requested_build not in self.server.config.get("_server_builds", {}):
                    raise ValueError(f"Unknown llama.cpp build: {requested_build}")
                if isinstance(body, dict) and isinstance(body.get("model_path"), str):
                    check_build_for_file(self.server.config.get("_server_builds", {}), requested_build, body["model_path"].strip())
                item = self.server.registry.add_model(body)
                self._json(HTTPStatus.CREATED, {"model": item, "catalog": self.server.registry.catalog()})
                return
            if route == "/api/models/remove":
                if self.server.manager.status()["status"] == "running":
                    raise RuntimeError("Stop the running model before removing launcher entries")
                item = self.server.registry.remove_model(body.get("id"))
                self._json(HTTPStatus.OK, {"model": item, "catalog": self.server.registry.catalog()})
                return
            if route == "/api/models/build":
                if self.server.manager.status()["status"] == "running":
                    raise RuntimeError("Stop the running model before changing a llama.cpp build")
                build_id = body.get("server_build")
                if build_id not in ("default", "strata") and build_id not in self.server.config.get("_server_builds", {}):
                    raise ValueError(f"Unknown llama.cpp build: {build_id}")
                build_target = next((item for item in self.server.registry.data["models"] if item["id"] == body.get("id")), None)
                if build_target is not None and build_id != "strata":
                    check_build_for_file(self.server.config.get("_server_builds", {}), build_id, build_target["model_path"])
                item = self.server.registry.update_model_build(body.get("id"), build_id)
                self._json(HTTPStatus.OK, {"model": item, "catalog": self.server.registry.catalog()})
                return
            if route == "/api/models/tray":
                # Tray visibility only affects the tray's Launch submenu, so it is safe while a model runs.
                item = self.server.registry.update_model_tray(body.get("id"), body.get("visible"))
                self._json(HTTPStatus.OK, {"model": item, "catalog": self.server.registry.catalog()})
                return
            if route == "/api/models/group":
                item = self.server.registry.update_model_group(body.get("id"), body.get("group"))
                self._json(HTTPStatus.OK, {"model": item, "catalog": self.server.registry.catalog()})
                return
            if route == "/api/profiles":
                profile_id = body.get("id")
                if not isinstance(profile_id, str):
                    raise ValueError("A profile id is required")
                item = self.server.registry.save_profile_settings(
                    profile_id,
                    body.get("action"),
                    body.get("settings"),
                    body.get("name"),
                )
                self._json(HTTPStatus.OK, {"profile": item, "catalog": self.server.registry.catalog()})
                return
            if route == "/api/profiles/performance":
                profile_id = body.get("id")
                if not isinstance(profile_id, str):
                    raise ValueError("A profile id is required")
                item = self.server.registry.update_profile_performance(profile_id, body.get("performance"))
                self._json(HTTPStatus.OK, {"profile": item, "catalog": self.server.registry.catalog()})
                return
            self._error(HTTPStatus.NOT_FOUND, "Not found")
        except KeyError as exc:
            self._error(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except RuntimeError as exc:
            self._error(HTTPStatus.CONFLICT, str(exc))
        except FileNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, str(exc))
        except Exception as exc:
            LOGGER.exception("Request failed")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))


if os.name == "nt":
    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(
        LRESULT,
        wintypes.HWND,
        wintypes.UINT,
        wintypes.WPARAM,
        wintypes.LPARAM,
    )

    class WNDCLASSW(ctypes.Structure):
        _fields_ = (
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
        )

    class NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = (
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", wintypes.HICON),
            ("szTip", wintypes.WCHAR * 128),
            ("dwState", wintypes.DWORD),
            ("dwStateMask", wintypes.DWORD),
            ("szInfo", wintypes.WCHAR * 256),
            ("uTimeoutOrVersion", wintypes.UINT),
            ("szInfoTitle", wintypes.WCHAR * 64),
            ("dwInfoFlags", wintypes.DWORD),
        )


class WindowsTrayIcon:
    WM_TRAY = 0x8001
    WM_COMMAND = 0x0111
    WM_CLOSE = 0x0010
    WM_DESTROY = 0x0002
    WM_RBUTTONUP = 0x0205
    WM_CONTEXTMENU = 0x007B
    NIM_ADD = 0x00000000
    NIM_MODIFY = 0x00000001
    NIM_DELETE = 0x00000002
    NIF_MESSAGE = 0x00000001
    NIF_ICON = 0x00000002
    NIF_TIP = 0x00000004
    NIF_INFO = 0x00000010
    NIIF_NONE = 0x00000000
    NIIF_INFO = 0x00000001
    NIIF_WARNING = 0x00000002
    NIIF_ERROR = 0x00000003
    MF_STRING = 0x00000000
    MF_GRAYED = 0x00000001
    MF_CHECKED = 0x00000008
    MF_POPUP = 0x00000010
    MF_SEPARATOR = 0x00000800
    TPM_RIGHTBUTTON = 0x0002
    TPM_BOTTOMALIGN = 0x0020
    IMAGE_ICON = 1
    LR_LOADFROMFILE = 0x0010
    LR_DEFAULTSIZE = 0x0040
    CMD_OPEN = 1001
    CMD_STOP = 1002
    CMD_QUIT = 1003
    CMD_OPENCODE = 1004
    CMD_RESTART = 1005
    CMD_OPEN_API = 1006
    CMD_COPY_API_URL = 1007
    CMD_COPY_ALIAS = 1008
    CMD_APPLY_OPTIONS = 1009
    CMD_GOOSE = 1010
    CMD_SWAMPNET = 1012
    CMD_CHECK_UPDATES = 1013
    CMD_LAUNCH_BASE = 2000
    CMD_SERVICE_BASE = 3000
    CMD_OPTION_BASE = 4000

    def __init__(
        self,
        url: str,
        icon_path: Path,
        on_stop,
        on_quit,
        get_menu_state=None,
        on_launch=None,
        on_restart=None,
        on_copy_text=None,
        on_service_action=None,
        on_open_opencode=None,
        on_apply_options=None,
        on_open_goose=None,
        on_open_swampnet=None,
        on_check_updates=None,
    ) -> None:
        self.url = url
        self.icon_path = icon_path
        self.on_stop = on_stop
        self.on_quit = on_quit
        self.get_menu_state = get_menu_state
        self.on_launch = on_launch
        self.on_restart = on_restart
        self.on_copy_text = on_copy_text
        self.on_service_action = on_service_action
        self.on_open_opencode = on_open_opencode
        self.on_apply_options = on_apply_options
        self.on_open_goose = on_open_goose
        self.on_open_swampnet = on_open_swampnet
        self.on_check_updates = on_check_updates
        self._launch_commands: dict[int, str] = {}
        self._service_commands: dict[int, tuple] = {}
        self._option_commands: dict[int, tuple] = {}
        self._launch_options: dict = default_tray_launch_options()
        self._active_api_open_url = ""
        self._active_api_copy_url = ""
        self._active_alias = ""
        self.thread: threading.Thread | None = None
        self.ready = threading.Event()
        self.hwnd = None
        self.hicon = None
        self.notify_data = None
        self._notify_lock = threading.RLock()
        self._wndproc = None

    def start(self) -> None:
        if os.name != "nt":
            return
        self.thread = threading.Thread(target=self._run, name="launchpad-tray", daemon=True)
        self.thread.start()
        self.ready.wait(timeout=5)

    def stop(self) -> None:
        if os.name == "nt" and self.hwnd:
            ctypes.windll.user32.PostMessageW(self.hwnd, self.WM_CLOSE, 0, 0)

    def _remove_icon(self) -> None:
        with self._notify_lock:
            if self.notify_data is not None:
                ctypes.windll.shell32.Shell_NotifyIconW(self.NIM_DELETE, ctypes.byref(self.notify_data))
                self.notify_data = None

    def _restore_icon(self) -> None:
        with self._notify_lock:
            if self.notify_data is None:
                return
            if ctypes.windll.shell32.Shell_NotifyIconW(self.NIM_ADD, ctypes.byref(self.notify_data)):
                LOGGER.info("Windows tray icon restored after the taskbar was recreated")
            else:
                LOGGER.warning("Unable to restore the Windows tray icon")

    def show_notification(self, title: str, message: str, *, error: bool = False) -> bool:
        """Display a Windows taskbar balloon notification from the tray icon."""
        if os.name != "nt":
            return False
        clean_title = " ".join(str(title or "Local Model Launchpad").split())[:63]
        clean_message = " ".join(str(message or "").split())[:255]
        if not clean_message:
            return False
        with self._notify_lock:
            if self.notify_data is None or not self.hwnd:
                return False
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = self.hwnd
            nid.uID = 1
            nid.uFlags = self.NIF_MESSAGE | self.NIF_ICON | self.NIF_TIP | self.NIF_INFO
            nid.uCallbackMessage = self.WM_TRAY
            nid.hIcon = self.hicon or self.notify_data.hIcon
            nid.szTip = "Local Model Launchpad"
            nid.szInfoTitle = clean_title
            nid.szInfo = clean_message
            nid.uTimeoutOrVersion = 10000
            nid.dwInfoFlags = self.NIIF_ERROR if error else self.NIIF_INFO
            return bool(ctypes.windll.shell32.Shell_NotifyIconW(self.NIM_MODIFY, ctypes.byref(nid)))

    def get_launch_options(self) -> dict:
        with self._notify_lock:
            return dict(self._launch_options)

    def _prepare_menu_data(self, state: dict) -> dict:
        running = bool(state.get("running"))
        running_port = state.get("running_port") if running else None
        self._launch_commands = {}
        self._service_commands = {}
        self._option_commands = {}
        self._active_api_open_url = f"http://127.0.0.1:{running_port}/v1/models" if running_port else ""
        self._active_api_copy_url = f"http://127.0.0.1:{running_port}/v1" if running_port else ""
        self._active_alias = str(state.get("running_alias") or "").strip() if running else ""

        next_launch_id = self.CMD_LAUNCH_BASE
        model_groups = []
        for model in state.get("models") or []:
            profiles = model.get("profiles") or []
            if not profiles:
                continue
            profile_entries = []
            for profile in profiles:
                cmd_id = next_launch_id
                next_launch_id += 1
                self._launch_commands[cmd_id] = profile["id"]
                profile_entries.append({
                    "id": profile["id"],
                    "name": str(profile["name"])[:120],
                    "cmd_id": cmd_id,
                    "checked": profile["id"] == state.get("running_profile_id"),
                })
            model_groups.append({"name": str(model["name"])[:120], "profiles": profile_entries})

        next_service_id = self.CMD_SERVICE_BASE
        service_groups = []
        for service in state.get("services") or []:
            open_url = str(service.get("open_url") or "")
            open_cmd = next_service_id
            next_service_id += 1
            if open_url:
                self._service_commands[open_cmd] = ("open", open_url)
            actions = []
            if self.on_service_action is not None and service.get("controllable"):
                for action, label_text, enabled_key in (
                    ("start", "Start", "can_start"),
                    ("stop", "Stop", "can_stop"),
                    ("restart", "Restart", "can_restart"),
                ):
                    cmd_id = next_service_id
                    next_service_id += 1
                    self._service_commands[cmd_id] = ("service", service["id"], action)
                    actions.append({
                        "cmd_id": cmd_id,
                        "label": label_text,
                        "enabled": bool(service.get(enabled_key)),
                    })
            service_groups.append({
                "id": service["id"],
                "label": f"{service['name']} ({'Live' if service.get('live') else 'Stopped'})"[:120],
                "open_cmd": open_cmd,
                "can_open": bool(open_url),
                "actions": actions,
            })

        launch_opts = self.get_launch_options()
        next_option_id = self.CMD_OPTION_BASE

        def add_option_choice(key: str, value, label: str, checked: bool) -> dict:
            nonlocal next_option_id
            cmd_id = next_option_id
            next_option_id += 1
            self._option_commands[cmd_id] = (key, value)
            return {"cmd_id": cmd_id, "label": label, "checked": checked, "value": value}

        context_items = [
            add_option_choice("context", value, label, launch_opts.get("context") == value)
            for label, value in (
                ("Profile default", None),
                ("32K (32768)", 32768),
                ("64K (65536)", 65536),
                ("128K (131072)", 131072),
                ("256K (262144)", 262144),
            )
        ]
        kv_items = [
            add_option_choice("kv_cache", value, label, launch_opts.get("kv_cache", "auto") == value)
            for label, value in (
                ("Auto (q8_0 at 128K+, f16 below)", "auto"),
                ("Profile default", "default"),
                ("f16 (exact default)", "f16"),
                ("q8_0 (fast 128K / low VRAM)", "q8_0"),
                ("Mixed (K q8_0 / V f16)", "q8_f16"),
            )
        ]
        mtp_items = [
            add_option_choice("mtp", value, label, launch_opts.get("mtp") is value)
            for label, value in (
                ("Profile default", None),
                ("Off", False),
                ("On (supported models)", True),
            )
        ]
        reset_cmd = next_option_id
        self._option_commands[reset_cmd] = ("reset", None)
        has_overrides = launch_opts != default_tray_launch_options()
        options_summary = format_tray_options_summary(launch_opts)
        options_label = (
            f"Launch options ({options_summary})"[:120]
            if has_overrides
            else "Launch options (KV: Auto 128K+)"
        )

        return {
            "running": running,
            "running_name": str(state.get("running_name") or "llama-server"),
            "external": bool(state.get("external")),
            "can_stop": bool(state.get("can_stop", True)),
            "model_groups": model_groups,
            "service_groups": service_groups,
            "context_items": context_items,
            "kv_items": kv_items,
            "mtp_items": mtp_items,
            "reset_cmd": reset_cmd,
            "has_overrides": has_overrides,
            "options_summary": options_summary,
            "options_label": options_label,
        }

    def _handle_command(self, command: int) -> bool:
        if command == self.CMD_OPEN:
            webbrowser.open(self.url)
            return True
        if command == self.CMD_STOP:
            threading.Thread(target=self.on_stop, name="launchpad-stop-model", daemon=True).start()
            return True
        if command == self.CMD_RESTART and self.on_restart is not None:
            threading.Thread(target=self.on_restart, name="launchpad-restart-model", daemon=True).start()
            return True
        if command == self.CMD_APPLY_OPTIONS and self.on_apply_options is not None:
            threading.Thread(target=self.on_apply_options, name="launchpad-apply-tray-options", daemon=True).start()
            return True
        if command in self._option_commands:
            key, value = self._option_commands[command]
            with self._notify_lock:
                if key == "reset":
                    self._launch_options = default_tray_launch_options()
                else:
                    self._launch_options[key] = value
                summary = format_tray_options_summary(self._launch_options)
            self.show_notification("Tray launch options", summary)
            return True
        if command == self.CMD_OPEN_API and self._active_api_open_url:
            webbrowser.open(self._active_api_open_url)
            return True
        if command == self.CMD_COPY_API_URL and self._active_api_copy_url and self.on_copy_text is not None:
            threading.Thread(
                target=self.on_copy_text,
                args=(self._active_api_copy_url,),
                name="launchpad-copy-api-url",
                daemon=True,
            ).start()
            return True
        if command == self.CMD_COPY_ALIAS and self._active_alias and self.on_copy_text is not None:
            threading.Thread(
                target=self.on_copy_text,
                args=(self._active_alias,),
                name="launchpad-copy-alias",
                daemon=True,
            ).start()
            return True
        if command == self.CMD_OPENCODE and self.on_open_opencode is not None:
            threading.Thread(target=self.on_open_opencode, name="launchpad-opencode", daemon=True).start()
            return True
        if command == self.CMD_GOOSE and self.on_open_goose is not None:
            threading.Thread(target=self.on_open_goose, name="launchpad-goose", daemon=True).start()
            return True
        if command == self.CMD_SWAMPNET and self.on_open_swampnet is not None:
            threading.Thread(target=self.on_open_swampnet, name="launchpad-swampnet", daemon=True).start()
            return True
        if command == self.CMD_CHECK_UPDATES and self.on_check_updates is not None:
            threading.Thread(target=self.on_check_updates, name="launchpad-check-updates", daemon=True).start()
            return True
        if command in self._launch_commands and self.on_launch is not None:
            profile_id = self._launch_commands[command]
            threading.Thread(
                target=self.on_launch,
                args=(profile_id,),
                name="launchpad-launch-model",
                daemon=True,
            ).start()
            return True
        if command in self._service_commands:
            spec = self._service_commands[command]
            if spec[0] == "open":
                webbrowser.open(spec[1])
                return True
            if spec[0] == "service" and self.on_service_action is not None:
                _, service_id, action = spec
                threading.Thread(
                    target=self.on_service_action,
                    args=(service_id, action),
                    name=f"launchpad-service-{service_id}-{action}",
                    daemon=True,
                ).start()
                return True
        return False

    def _show_menu(self) -> None:
        user32 = ctypes.windll.user32
        menu = user32.CreatePopupMenu()
        if not menu:
            return
        try:
            state = {}
            if self.get_menu_state is not None:
                try:
                    state = self.get_menu_state() or {}
                except Exception:
                    LOGGER.exception("Unable to read tray menu state")
            prepared = self._prepare_menu_data(state)
            running = prepared["running"]
            if running:
                label = f"Running: {prepared['running_name']}"
                user32.AppendMenuW(menu, self.MF_STRING | self.MF_GRAYED, 0, label[:120])
                user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
            user32.AppendMenuW(menu, self.MF_STRING, self.CMD_OPEN, "Open Launchpad")
            options_menu = user32.CreatePopupMenu()
            ctx_menu = user32.CreatePopupMenu()
            for index, item in enumerate(prepared["context_items"]):
                if index == 1:
                    user32.AppendMenuW(ctx_menu, self.MF_SEPARATOR, 0, None)
                flags = self.MF_STRING | (self.MF_CHECKED if item["checked"] else 0)
                user32.AppendMenuW(ctx_menu, flags, item["cmd_id"], item["label"])
            user32.AppendMenuW(options_menu, self.MF_POPUP, ctx_menu, "Context")

            kv_menu = user32.CreatePopupMenu()
            for index, item in enumerate(prepared["kv_items"]):
                if index == 2:
                    user32.AppendMenuW(kv_menu, self.MF_SEPARATOR, 0, None)
                flags = self.MF_STRING | (self.MF_CHECKED if item["checked"] else 0)
                user32.AppendMenuW(kv_menu, flags, item["cmd_id"], item["label"])
            user32.AppendMenuW(options_menu, self.MF_POPUP, kv_menu, "KV cache")

            mtp_menu = user32.CreatePopupMenu()
            for item in prepared["mtp_items"]:
                flags = self.MF_STRING | (self.MF_CHECKED if item["checked"] else 0)
                user32.AppendMenuW(mtp_menu, flags, item["cmd_id"], item["label"])
            user32.AppendMenuW(options_menu, self.MF_POPUP, mtp_menu, "MTP draft head")

            can_apply = running and prepared["can_stop"] and not prepared["external"]
            if running and self.on_apply_options is not None:
                user32.AppendMenuW(options_menu, self.MF_SEPARATOR, 0, None)
                user32.AppendMenuW(
                    options_menu,
                    self.MF_STRING | (0 if can_apply else self.MF_GRAYED),
                    self.CMD_APPLY_OPTIONS,
                    "Apply options & restart active model",
                )
            user32.AppendMenuW(options_menu, self.MF_SEPARATOR, 0, None)
            user32.AppendMenuW(
                options_menu,
                self.MF_STRING | (0 if prepared["has_overrides"] else self.MF_GRAYED),
                prepared["reset_cmd"],
                "Reset to defaults",
            )
            user32.AppendMenuW(menu, self.MF_POPUP, options_menu, prepared["options_label"])

            if prepared["model_groups"] and self.on_launch is not None:
                launch_menu = user32.CreatePopupMenu()
                for model in prepared["model_groups"]:
                    model_menu = user32.CreatePopupMenu()
                    for profile in model["profiles"]:
                        flags = self.MF_STRING
                        if running:
                            flags |= self.MF_GRAYED
                        if profile["checked"]:
                            flags |= self.MF_CHECKED
                        user32.AppendMenuW(model_menu, flags, profile["cmd_id"], profile["name"])
                    user32.AppendMenuW(launch_menu, self.MF_POPUP, model_menu, model["name"])
                user32.AppendMenuW(
                    menu,
                    self.MF_POPUP | (self.MF_GRAYED if running else 0),
                    launch_menu,
                    "Launch model (stop the running one first)" if running else "Launch model",
                )
            if running:
                if self.on_restart is not None:
                    restart_enabled = prepared["can_stop"] and not prepared["external"]
                    user32.AppendMenuW(
                        menu,
                        self.MF_STRING | (0 if restart_enabled else self.MF_GRAYED),
                        self.CMD_RESTART,
                        "Restart active model",
                    )
                if self.on_apply_options is not None and prepared["has_overrides"]:
                    user32.AppendMenuW(
                        menu,
                        self.MF_STRING | (0 if can_apply else self.MF_GRAYED),
                        self.CMD_APPLY_OPTIONS,
                        "Apply tray options & restart",
                    )
                user32.AppendMenuW(
                    menu,
                    self.MF_STRING | (0 if prepared["can_stop"] else self.MF_GRAYED),
                    self.CMD_STOP,
                    "Stop server",
                )
                if self._active_api_open_url:
                    user32.AppendMenuW(menu, self.MF_STRING, self.CMD_OPEN_API, "Open API endpoint")
                    if self.on_copy_text is not None:
                        user32.AppendMenuW(menu, self.MF_STRING, self.CMD_COPY_API_URL, "Copy API URL")
                if self._active_alias and self.on_copy_text is not None:
                    user32.AppendMenuW(
                        menu,
                        self.MF_STRING,
                        self.CMD_COPY_ALIAS,
                        f"Copy model alias ({self._active_alias})"[:120],
                    )
            else:
                user32.AppendMenuW(menu, self.MF_STRING | self.MF_GRAYED, self.CMD_STOP, "Stop server")

            if prepared["service_groups"]:
                services_menu = user32.CreatePopupMenu()
                for service in prepared["service_groups"]:
                    svc_menu = user32.CreatePopupMenu()
                    user32.AppendMenuW(
                        svc_menu,
                        self.MF_STRING | (0 if service["can_open"] else self.MF_GRAYED),
                        service["open_cmd"],
                        "Open",
                    )
                    if service["actions"]:
                        user32.AppendMenuW(svc_menu, self.MF_SEPARATOR, 0, None)
                        for action in service["actions"]:
                            user32.AppendMenuW(
                                svc_menu,
                                self.MF_STRING | (0 if action["enabled"] else self.MF_GRAYED),
                                action["cmd_id"],
                                action["label"],
                            )
                    user32.AppendMenuW(services_menu, self.MF_POPUP, svc_menu, service["label"])
                user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
                user32.AppendMenuW(menu, self.MF_POPUP, services_menu, "Connected services")

            if any((self.on_open_opencode, self.on_open_goose, self.on_open_swampnet)):
                user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
            if self.on_open_opencode is not None:
                user32.AppendMenuW(menu, self.MF_STRING, self.CMD_OPENCODE, "Open OpenCode")
            if self.on_open_goose is not None:
                user32.AppendMenuW(menu, self.MF_STRING, self.CMD_GOOSE, "Open Goose")
            if self.on_open_swampnet is not None:
                user32.AppendMenuW(menu, self.MF_STRING, self.CMD_SWAMPNET, "Open Swampnet")
            if self.on_check_updates is not None:
                user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
                user32.AppendMenuW(menu, self.MF_STRING, self.CMD_CHECK_UPDATES, "Check for updates")
            user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
            user32.AppendMenuW(menu, self.MF_STRING, self.CMD_QUIT, "Quit")
            point = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(point))
            user32.SetForegroundWindow(self.hwnd)
            user32.TrackPopupMenu(
                menu,
                self.TPM_RIGHTBUTTON | self.TPM_BOTTOMALIGN,
                point.x,
                point.y,
                0,
                self.hwnd,
                None,
            )
        finally:
            user32.DestroyMenu(menu)

    def _run(self) -> None:
        try:
            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32
            kernel32 = ctypes.windll.kernel32
            kernel32.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
            kernel32.GetModuleHandleW.restype = wintypes.HMODULE
            user32.RegisterClassW.argtypes = (ctypes.POINTER(WNDCLASSW),)
            user32.RegisterClassW.restype = wintypes.ATOM
            user32.CreateWindowExW.argtypes = (
                wintypes.DWORD,
                wintypes.LPCWSTR,
                wintypes.LPCWSTR,
                wintypes.DWORD,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.HWND,
                wintypes.HMENU,
                wintypes.HINSTANCE,
                wintypes.LPVOID,
            )
            user32.CreateWindowExW.restype = wintypes.HWND
            user32.LoadImageW.argtypes = (
                wintypes.HINSTANCE,
                wintypes.LPCWSTR,
                wintypes.UINT,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            )
            user32.LoadImageW.restype = wintypes.HANDLE
            user32.LoadIconW.argtypes = (wintypes.HINSTANCE, ctypes.c_void_p)
            user32.LoadIconW.restype = wintypes.HICON
            user32.CreatePopupMenu.restype = wintypes.HMENU
            user32.AppendMenuW.argtypes = (wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR)
            user32.AppendMenuW.restype = wintypes.BOOL
            user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
            user32.GetCursorPos.restype = wintypes.BOOL
            user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
            user32.SetForegroundWindow.restype = wintypes.BOOL
            user32.TrackPopupMenu.argtypes = (
                wintypes.HMENU,
                wintypes.UINT,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.HWND,
                wintypes.LPRECT,
            )
            user32.TrackPopupMenu.restype = wintypes.BOOL
            user32.DestroyMenu.argtypes = (wintypes.HMENU,)
            user32.DestroyMenu.restype = wintypes.BOOL
            user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
            user32.PostMessageW.restype = wintypes.BOOL
            user32.DestroyWindow.argtypes = (wintypes.HWND,)
            user32.DestroyWindow.restype = wintypes.BOOL
            user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
            user32.GetMessageW.restype = wintypes.BOOL
            user32.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
            user32.TranslateMessage.restype = wintypes.BOOL
            user32.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)
            user32.DispatchMessageW.restype = LRESULT
            user32.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
            user32.DefWindowProcW.restype = LRESULT
            shell32.Shell_NotifyIconW.argtypes = (wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW))
            shell32.Shell_NotifyIconW.restype = wintypes.BOOL
            instance = kernel32.GetModuleHandleW(None)
            class_name = f"LocalModelLaunchpadTray_{os.getpid()}"
            # Explorer broadcasts this when it rebuilds the taskbar, which drops every tray icon.
            user32.RegisterWindowMessageW.argtypes = (wintypes.LPCWSTR,)
            user32.RegisterWindowMessageW.restype = wintypes.UINT
            taskbar_created = user32.RegisterWindowMessageW("TaskbarCreated")

            @WNDPROC
            def window_proc(hwnd, message, wparam, lparam):
                if message == self.WM_TRAY and lparam in (self.WM_RBUTTONUP, self.WM_CONTEXTMENU):
                    self._show_menu()
                    return 0
                if message == self.WM_COMMAND:
                    command = int(wparam) & 0xFFFF
                    if command == self.CMD_QUIT:
                        self._remove_icon()
                        threading.Thread(target=self.on_quit, name="launchpad-quit", daemon=True).start()
                        user32.DestroyWindow(hwnd)
                        return 0
                    if self._handle_command(command):
                        return 0
                if taskbar_created and message == taskbar_created:
                    self._restore_icon()
                    return 0
                if message == self.WM_CLOSE:
                    self._remove_icon()
                    user32.DestroyWindow(hwnd)
                    return 0
                if message == self.WM_DESTROY:
                    user32.PostQuitMessage(0)
                    return 0
                return user32.DefWindowProcW(hwnd, message, wparam, lparam)

            self._wndproc = window_proc
            window_class = WNDCLASSW()
            window_class.lpfnWndProc = window_proc
            window_class.hInstance = instance
            window_class.lpszClassName = class_name
            if not user32.RegisterClassW(ctypes.byref(window_class)):
                raise ctypes.WinError()
            self.hwnd = user32.CreateWindowExW(
                0, class_name, "Local Model Launchpad", 0,
                0, 0, 0, 0, None, None, instance, None,
            )
            if not self.hwnd:
                raise ctypes.WinError()
            self.hicon = user32.LoadImageW(
                None,
                str(self.icon_path),
                self.IMAGE_ICON,
                0,
                0,
                self.LR_LOADFROMFILE | self.LR_DEFAULTSIZE,
            )
            if not self.hicon:
                self.hicon = user32.LoadIconW(None, ctypes.c_void_p(32512))
            notify_data = NOTIFYICONDATAW()
            notify_data.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            notify_data.hWnd = self.hwnd
            notify_data.uID = 1
            notify_data.uFlags = self.NIF_MESSAGE | self.NIF_ICON | self.NIF_TIP
            notify_data.uCallbackMessage = self.WM_TRAY
            notify_data.hIcon = self.hicon
            notify_data.szTip = "Local Model Launchpad"
            if not shell32.Shell_NotifyIconW(self.NIM_ADD, ctypes.byref(notify_data)):
                raise ctypes.WinError()
            with self._notify_lock:
                self.notify_data = notify_data
            LOGGER.info("Windows tray icon started")
            self.ready.set()
            message = wintypes.MSG()
            while True:
                message_result = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
                if message_result == -1:
                    raise ctypes.WinError()
                if message_result == 0:
                    break
                user32.TranslateMessage(ctypes.byref(message))
                user32.DispatchMessageW(ctypes.byref(message))
        except Exception:
            LOGGER.exception("Unable to start Windows tray icon")
            self.ready.set()
        finally:
            self._remove_icon()
            self.hwnd = None


def stop_manager_if_running(manager: LaunchManager) -> None:
    try:
        if manager.status().get("status") == "running":
            manager.stop()
    except Exception:
        LOGGER.exception("Unable to stop active model during launcher shutdown")


def _format_tray_error(error: Exception) -> str:
    detail = " ".join(str(error or type(error).__name__).split())
    suffix = " (see web-launcher.log)"
    max_detail = 255 - len(suffix)
    if len(detail) > max_detail:
        detail = detail[: max(0, max_detail - 3)].rstrip() + "..."
    return f"{detail}{suffix}"


def default_tray_launch_options() -> dict:
    return {"context": None, "kv_cache": "auto", "mtp": None}


def format_tray_options_summary(tray_options: dict | None) -> str:
    opts = {**default_tray_launch_options(), **(tray_options or {})}
    ctx = opts.get("context")
    kv = opts.get("kv_cache", "auto")
    mtp = opts.get("mtp")
    parts: list[str] = []
    if ctx is not None:
        parts.append(f"{int(ctx) // 1024}K" if int(ctx) % 1024 == 0 else str(ctx))
    if kv == "auto" and ctx is not None:
        parts.append("q8_0 KV" if int(ctx) >= 128_000 else "f16 KV")
    elif kv == "f16":
        parts.append("f16 KV")
    elif kv == "q8_0":
        parts.append("q8_0 KV")
    elif kv == "q8_f16":
        parts.append("K:q8_0/V:f16")
    elif kv == "default":
        parts.append("KV: profile default")
    if mtp is True:
        parts.append("MTP on")
    elif mtp is False:
        parts.append("MTP off")
    return " · ".join(parts) if parts else "Auto KV (q8_0 >= 128K, f16 < 128K)"


def resolve_tray_launch_options(model: dict, profile: dict, tray_options: dict | None) -> dict:
    """Resolve tray launch overrides, defaulting to q8_0 KV cache at 128K+ and f16 below when overriding."""
    opts = {**default_tray_launch_options(), **(tray_options or {})}
    custom: dict = {}
    ctx_override = opts.get("context")
    effective_ctx = int(profile.get("context", model["context"]))
    if ctx_override is not None:
        effective_ctx = int(ctx_override)
        custom["context"] = effective_ctx
    kv_mode = opts.get("kv_cache", "auto")
    if kv_mode == "auto":
        if ctx_override is not None:
            kv_val = "q8_0" if effective_ctx >= 128_000 else "f16"
            custom["cache_type_k"] = kv_val
            custom["cache_type_v"] = kv_val
    elif kv_mode == "f16":
        custom["cache_type_k"] = "f16"
        custom["cache_type_v"] = "f16"
    elif kv_mode == "q8_0":
        custom["cache_type_k"] = "q8_0"
        custom["cache_type_v"] = "q8_0"
    elif kv_mode == "q8_f16":
        custom["cache_type_k"] = "q8_0"
        custom["cache_type_v"] = "f16"
    mtp_override = opts.get("mtp")
    if mtp_override is not None and profile_mtp_available(model, profile):
        custom["mtp"] = bool(mtp_override)
    return custom


def summarize_tray_launch(status: dict | None) -> str:
    """Format a concise tray balloon summary showing active port, context, KV cache, and MTP state."""
    current = (status or {}).get("current") or (status or {})
    name = str(current.get("name") or "Model server").strip()
    resolved = current.get("resolved_options") or {}
    parts = [f"port {current['port']}"] if current.get("port") else []
    if resolved.get("context"):
        parts.append(f"{int(resolved['context'])} ctx")
    perf = resolved.get("performance") or {}
    ck = perf.get("cache_type_k")
    cv = perf.get("cache_type_v")
    if ck and cv:
        parts.append(f"{ck} KV" if ck == cv else f"K:{ck}/V:{cv}")
    if "mtp" in resolved:
        parts.append("MTP on" if resolved.get("mtp") else "MTP off")
    detail = " · ".join(parts)
    return f"{name} ready ({detail})" if detail else f"{name} ready"


def stop_model_from_tray(manager: LaunchManager, on_error=None) -> dict | None:
    try:
        result = manager.stop()
        LOGGER.info("Model server stopped from Windows tray")
        return result
    except RuntimeError as error:
        if str(error) == "No model is running":
            LOGGER.info("Tray stop requested with no model server running")
            return {"status": "idle"}
        LOGGER.exception("Unable to stop model server from Windows tray")
        if on_error is not None:
            on_error("Stop failed", _format_tray_error(error))
    except Exception as error:
        LOGGER.exception("Unable to stop model server from Windows tray")
        if on_error is not None:
            on_error("Stop failed", _format_tray_error(error))
    return None


def build_tray_handlers(
    manager: LaunchManager,
    config: dict,
    server,
    *,
    notify=None,
    copy_text=copy_text_to_clipboard,
    open_path=None,
    get_launch_options=None,
) -> dict:
    """Build Windows tray callbacks that emit balloon notifications on errors and ready state."""
    def emit(title: str, message: str, *, error: bool = False) -> None:
        if notify is not None:
            try:
                notify(title, message, error=error)
            except Exception:
                LOGGER.debug("Unable to display tray notification", exc_info=True)

    def stop_from_tray() -> None:
        LOGGER.info("Stop-model requested from Windows tray")
        stop_model_from_tray(manager, on_error=lambda title, msg: emit(title, msg, error=True))

    def restart_from_tray() -> None:
        LOGGER.info("Restart-model requested from Windows tray")
        try:
            status = manager.restart_current()
        except Exception as error:
            LOGGER.exception("Unable to restart model from Windows tray")
            emit("Restart failed", _format_tray_error(error), error=True)
        else:
            emit("Model restarted", summarize_tray_launch(status))

    def launch_from_tray(profile_id: str) -> None:
        tray_opts = get_launch_options() if get_launch_options is not None else default_tray_launch_options()
        LOGGER.info("Launch requested from Windows tray: profile=%s tray_options=%r", profile_id, tray_opts)
        try:
            model, profile = manager.registry.resolve(profile_id)
            custom_options = resolve_tray_launch_options(model, profile, tray_opts)
            status = manager.launch(profile_id, custom_options or None)
        except Exception as error:
            LOGGER.exception("Unable to launch profile from Windows tray: %s", profile_id)
            emit("Launch failed", _format_tray_error(error), error=True)
        else:
            emit("Model ready", summarize_tray_launch(status))

    def apply_options_from_tray() -> None:
        tray_opts = get_launch_options() if get_launch_options is not None else default_tray_launch_options()
        LOGGER.info("Apply tray options requested: tray_options=%r", tray_opts)
        try:
            current = manager.status()
            if current.get("status") != "running":
                raise RuntimeError("No model is running")
            profile_id = str(current.get("id") or "")
            if current.get("external") or not profile_id:
                raise RuntimeError("Cannot apply options to an externally launched llama-server; stop it and launch a Launchpad profile instead")
            model, profile = manager.registry.resolve(profile_id)
            custom_options = resolve_tray_launch_options(model, profile, tray_opts)
            status = manager.restart_current(options_override=custom_options)
        except Exception as error:
            LOGGER.exception("Unable to apply tray options to active model")
            emit("Apply options failed", _format_tray_error(error), error=True)
        else:
            emit("Model restarted", summarize_tray_launch(status))

    def copy_from_tray(text: str) -> None:
        if not copy_text(text):
            emit("Clipboard copy failed", "Could not copy text to the Windows clipboard.", error=True)

    def service_action_from_tray(service_id: str, action: str) -> None:
        LOGGER.info("Service action requested from Windows tray: service=%s action=%s", service_id, action)
        try:
            with server.service_lock:
                control_service(config, service_id, action)
        except Exception as error:
            LOGGER.exception("Unable to %s service %s from Windows tray", action, service_id)
            emit(f"{service_id} {action} failed", _format_tray_error(error), error=True)

    open_opencode = None
    configured_app = (config.get("_opencode") or {}).get("app")
    if configured_app and resolve_opencode_app(configured_app):

        def open_opencode() -> None:
            LOGGER.info("Opening OpenCode from Windows tray")
            try:
                open_opencode_app(config.get("_opencode"), open_path)
            except Exception as error:
                LOGGER.exception("Unable to open OpenCode")
                emit("OpenCode failed", _format_tray_error(error), error=True)

    open_goose = None
    if resolve_goose_app(config.get("_goose")):

        def open_goose() -> None:
            LOGGER.info("Opening Goose from Windows tray")
            try:
                open_goose_app(config.get("_goose"), open_path)
            except Exception as error:
                LOGGER.exception("Unable to open Goose")
                emit("Goose failed", _format_tray_error(error), error=True)

    open_swampnet = None
    if resolve_swampnet_app(config.get("_swampnet")):

        def open_swampnet() -> None:
            LOGGER.info("Opening Swampnet from Windows tray")
            try:
                open_swampnet_app(config.get("_swampnet"), open_path)
            except Exception as error:
                LOGGER.exception("Unable to open Swampnet")
                emit("Swampnet failed", _format_tray_error(error), error=True)

    def check_updates_from_tray() -> None:
        LOGGER.info("GitHub update check requested from Windows tray")
        result = server.updater.check(force=True)
        if result.get("state") == "error":
            emit("Update check failed", str(result.get("msg") or "Unknown error"), error=True)
        elif result.get("state") == "available":
            emit("Update available", str(result.get("msg") or "A newer version is available on GitHub"))
        else:
            emit("Launchpad updates", str(result.get("msg") or f"Up to date (v{app_version.VERSION})"))

    return {
        "stop": stop_from_tray,
        "restart": restart_from_tray,
        "launch": launch_from_tray,
        "apply_options": apply_options_from_tray,
        "copy": copy_from_tray,
        "service": service_action_from_tray,
        "open_opencode": open_opencode,
        "open_goose": open_goose,
        "open_swampnet": open_swampnet,
        "check_updates": check_updates_from_tray,
    }


def run() -> None:
    parser = argparse.ArgumentParser(description="Self-contained local model launchpad")
    parser.add_argument("--host", help="Override the configured bind address")
    parser.add_argument("--port", type=int, help="Override the configured HTTP port")
    parser.add_argument("--check", action="store_true", help="Validate configuration and exit")
    args = parser.parse_args()
    config = load_config()
    preset_library = ModelCardPresetLibrary(PRESET_LIBRARY_PATH)
    registry = ModelRegistry(config["_models_path"], preset_library)
    if args.check:
        print(json.dumps({
            "ok": True,
            "models": len(registry.data["models"]),
            "profiles": len(registry.catalog()),
            "preset_library_entries": len(preset_library.entries),
            "networks": config["allowed_networks"],
        }))
        return
    host = args.host or config["host"]
    port = args.port if args.port is not None else int(config["port"])
    acquired, mutex_handle = acquire_single_instance()
    if not acquired:
        LOGGER.info("This Launchpad installation is already running; opening the existing instance")
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return
    atexit.register(release_single_instance, mutex_handle)

    def sync_opencode_for_context(active_context: int | None) -> None:
        sync_opencode_config(
            config.get("_opencode"),
            registry.data.get("models", []),
            int(config["server"]["port"]),
            active_context=active_context,
        )
        try:
            sync_goose_config(config.get("_goose"), int(config["server"]["port"]), active_context=active_context)
        except Exception:
            LOGGER.exception("Goose sync failed")

    manager = LaunchManager(config, registry, on_active_change=sync_opencode_for_context)

    def sync_opencode() -> None:
        status = manager.status()
        active_context = (
            (status.get("resolved_options") or {}).get("context")
            if status.get("status") == "running"
            else None
        )
        sync_opencode_for_context(active_context)

    registry.on_change = sync_opencode
    try:
        sync_opencode()
    except Exception:
        LOGGER.exception("Initial OpenCode sync failed")

    server = LauncherHTTPServer((host, port), RequestHandler, config, registry, manager, secrets.token_urlsafe(32))
    tray = None
    if os.name == "nt":
        tray: WindowsTrayIcon | None = None
        tray_handlers = build_tray_handlers(
            manager,
            config,
            server,
            notify=lambda title, msg, error=False: tray.show_notification(title, msg, error=error) if tray is not None else False,
            get_launch_options=lambda: tray.get_launch_options() if tray is not None else default_tray_launch_options(),
        )
        stop_from_tray = tray_handlers["stop"]
        restart_from_tray = tray_handlers["restart"]

        def quit_from_tray() -> None:
            LOGGER.info("Quit requested from Windows tray")
            stop_manager_if_running(manager)
            server.shutdown()

        def tray_menu_state() -> dict:
            status = manager.status()
            running = status.get("status") == "running"
            llama_mayhem = bool(config.get("llama_mayhem", False))
            return {
                "running": running,
                "running_profile_id": status.get("id"),
                "running_name": status.get("name"),
                "running_alias": status.get("alias"),
                "running_port": status.get("port") or int(config["server"]["port"]) if running else None,
                "external": bool(status.get("external")),
                "can_stop": bool(llama_mayhem or status.get("owned")),
                "models": registry.launch_menu(),
                "services": fast_tray_service_status(config),
            }

        tray = WindowsTrayIcon(
            f"http://127.0.0.1:{port}/",
            STATIC_DIR / "launchpad.ico",
            stop_from_tray,
            quit_from_tray,
            get_menu_state=tray_menu_state,
            on_launch=tray_handlers["launch"],
            on_restart=restart_from_tray,
            on_copy_text=tray_handlers["copy"],
            on_service_action=tray_handlers["service"],
            on_open_opencode=tray_handlers["open_opencode"],
            on_apply_options=tray_handlers["apply_options"],
            on_open_goose=tray_handlers["open_goose"],
            on_open_swampnet=tray_handlers["open_swampnet"],
            on_check_updates=tray_handlers["check_updates"],
        )
        tray.start()
    PID_PATH.write_text(str(os.getpid()), encoding="ascii")
    atexit.register(lambda: PID_PATH.unlink(missing_ok=True))
    LOGGER.info("Self-contained Launchpad starting on %s:%s profiles=%s", host, port, len(registry.catalog()))
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        if tray is not None:
            tray.stop()
        stop_manager_if_running(manager)
        server.server_close()
        PID_PATH.unlink(missing_ok=True)
        LOGGER.info("Launchpad stopped")


if __name__ == "__main__":
    run()
