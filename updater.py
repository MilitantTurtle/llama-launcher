"""Check GitHub for newer Local Model Launchpad releases or commits and update safely in place.

Supports both git clones and downloaded ZIP/source installs:
- Checks GitHub Releases (`/releases/latest`) first; if no releases are published yet,
  falls back to comparing the local git HEAD against `origin/main` / GitHub `commits/main`.
- Never initiates outbound network requests until the user explicitly asks to check or update.
- Never overwrites user local state (`config.json`, `models.json`, `settings.json`, `logs/`,
  `registry-backups/`, `managed-services.json`, `.launchpad/`).
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile

import version


LOGGER = logging.getLogger("local-model-launchpad")

REPO = "MilitantTurtle/llama-launcher"
RELEASES_API_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
COMMITS_API_URL = f"https://api.github.com/repos/{REPO}/commits/main"
RELEASES_URL = f"https://github.com/{REPO}/releases/latest"
REPO_URL = f"https://github.com/{REPO}"
MAIN_ZIP_URL = f"https://github.com/{REPO}/archive/refs/heads/main.zip"
USER_AGENT = f"LocalModelLaunchpad/{version.VERSION}"
SHA_RE = re.compile(r"SHA-?256[^\n`]*?`([0-9a-fA-F]{64})`")
MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# Local runtime/config paths that an archive update must NEVER overwrite or delete.
PRESERVED_NAMES = frozenset({
    "config.json",
    "models.json",
    "settings.json",
    "managed-services.json",
    "active-model.json",
    "web-launcher.pid",
    "data",
    "logs",
    "registry-backups",
    "settings-backups",
    "update-backups",
    ".launchpad",
    ".venv",
    ".git",
    "__pycache__",
})


def parse_version(value: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(value or ""))]
    return tuple(nums) if nums else (0,)


def is_newer(latest: str, current: str = version.VERSION) -> bool:
    a, b = parse_version(latest), parse_version(current)
    n = max(len(a), len(b))
    a = a + (0,) * (n - len(a))
    b = b + (0,) * (n - len(b))
    return a > b


def _extract_sha(body: str) -> str:
    match = SHA_RE.search(body or "")
    return match.group(1).lower() if match else ""


def _local_git_commit(app_dir: Path) -> str:
    if not (app_dir / ".git").exists():
        return ""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(app_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _is_git_repo(app_dir: Path) -> bool:
    return (app_dir / ".git").exists() and bool(shutil.which("git"))


class Updater:
    def __init__(self, app_dir: Path, *, urlopen_fn=None) -> None:
        self.app_dir = Path(app_dir).resolve()
        self.urlopen = urlopen_fn or urllib.request.urlopen
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        local_commit = _local_git_commit(self.app_dir)
        self.state = {
            "current": version.VERSION,
            "local_commit": local_commit[:7] if local_commit else "",
            "local_commit_full": local_commit,
            "install_mode": "git" if _is_git_repo(self.app_dir) else "zip",
            "state": "idle",
            "source": "",
            "latest": "",
            "latest_commit": "",
            "tag": "",
            "url": REPO_URL,
            "asset_name": "",
            "asset_url": "",
            "asset_size": 0,
            "sha256": "",
            "notes": "",
            "progress": 0,
            "msg": "",
            "restart_required": False,
            "checked_at": 0,
        }

    def info(self) -> dict:
        with self.lock:
            return dict(self.state)

    def _set(self, **kwargs) -> None:
        with self.lock:
            self.state.update(kwargs)

    def _fetch_json(self, url: str, timeout: float = 15.0) -> dict:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/vnd.github+json",
            },
        )
        with self.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read(2 * 1024 * 1024).decode("utf-8", "replace"))

    def check(self, *, force: bool = False) -> dict:
        with self.lock:
            busy = self.state["state"] in ("downloading", "verifying", "updating")
            recent = self.state["checked_at"] and (time.time() - self.state["checked_at"] < 180)
            if busy or (not force and recent and self.state["state"] in ("available", "uptodate")):
                return dict(self.state)
            self.state["state"] = "checking"
            self.state["msg"] = "Checking GitHub for updates..."

        local_commit = _local_git_commit(self.app_dir)
        install_mode = "git" if _is_git_repo(self.app_dir) else "zip"
        try:
            rel = None
            try:
                rel = self._fetch_json(RELEASES_API_URL)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise

            if isinstance(rel, dict) and rel.get("tag_name"):
                tag = str(rel.get("tag_name") or "").strip()
                latest = tag.lstrip("vV")
                html_url = str(rel.get("html_url") or RELEASES_URL)
                body = str(rel.get("body") or "")
                asset = None
                for item in rel.get("assets") or []:
                    name = str(item.get("name") or "")
                    if name.lower().endswith(".zip"):
                        asset = item
                        break
                zipball_url = str(rel.get("zipball_url") or "")
                asset_url = str(asset.get("browser_download_url") or "") if asset else zipball_url
                asset_name = str(asset.get("name") or f"llama-launcher-{tag}.zip") if asset else f"llama-launcher-{tag}.zip"
                sha = _extract_sha(body)
                if not sha and asset and str(asset.get("digest") or "").startswith("sha256:"):
                    sha = str(asset["digest"])[7:].lower()
                newer = bool(latest) and is_newer(latest, version.VERSION)
                self._set(
                    local_commit=local_commit[:7] if local_commit else "",
                    local_commit_full=local_commit,
                    install_mode=install_mode,
                    state="available" if newer else "uptodate",
                    source="release",
                    latest=latest or version.VERSION,
                    latest_commit="",
                    tag=tag,
                    url=html_url,
                    asset_name=asset_name,
                    asset_url=asset_url,
                    asset_size=int(asset.get("size") or 0) if asset else 0,
                    sha256=sha,
                    notes=body[:800],
                    progress=0,
                    msg=(
                        f"Launchpad v{latest} is available on GitHub"
                        if newer
                        else f"Launchpad is up to date (v{version.VERSION})"
                    ),
                    checked_at=int(time.time()),
                )
                return self.info()

            # Fallback when no GitHub Releases are published yet: check latest commit on main.
            commit = self._fetch_json(COMMITS_API_URL)
            remote_sha = str(commit.get("sha") or "").strip()
            commit_msg = str(((commit.get("commit") or {}).get("message") or "")).splitlines()[0][:200]
            html_url = str(commit.get("html_url") or REPO_URL)
            if local_commit and remote_sha:
                newer = remote_sha.lower() != local_commit.lower()
                msg = (
                    f"New commit on main ({remote_sha[:7]}: {commit_msg})"
                    if newer
                    else f"Up to date with main ({local_commit[:7]})"
                )
            elif remote_sha:
                newer = False
                msg = f"Latest commit on main is {remote_sha[:7]} ({commit_msg}). Local version is v{version.VERSION}."
            else:
                newer = False
                msg = f"Launchpad v{version.VERSION} (no release tags published yet)."

            self._set(
                local_commit=local_commit[:7] if local_commit else "",
                local_commit_full=local_commit,
                install_mode=install_mode,
                state="available" if newer else "uptodate",
                source="main",
                latest=remote_sha[:7] if remote_sha else version.VERSION,
                latest_commit=remote_sha,
                tag="main",
                url=html_url,
                asset_name="llama-launcher-main.zip",
                asset_url=MAIN_ZIP_URL,
                asset_size=0,
                sha256="",
                notes=commit_msg,
                progress=0,
                msg=msg,
                checked_at=int(time.time()),
            )
            return self.info()
        except Exception as exc:
            LOGGER.warning("GitHub update check failed: %s", exc)
            self._set(
                state="error",
                msg=f"Couldn't check GitHub for updates: {exc}",
                checked_at=int(time.time()),
            )
            return self.info()

    def apply_update(self) -> dict:
        """Apply an available update in place (git pull --ff-only, or verified zip overlay)."""
        with self.lock:
            if self.state["state"] in ("downloading", "verifying", "updating"):
                return dict(self.state)
            self.state["state"] = "updating"
            self.state["progress"] = 10
            self.state["msg"] = "Preparing update..."
        try:
            st = self.info()
            if not st["checked_at"]:
                st = self.check(force=True)
            if _is_git_repo(self.app_dir):
                return self._update_via_git()
            return self._update_via_zip(st)
        except Exception as exc:
            LOGGER.warning("Update failed: %s", exc)
            self._set(state="error", progress=0, msg=str(exc))
            raise

    def _update_via_git(self) -> dict:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(self.app_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if status_proc.returncode != 0:
            raise RuntimeError(status_proc.stderr.strip() or "git status failed")
        if status_proc.stdout.strip():
            raise RuntimeError(
                "Local tracked files have uncommitted edits. Commit or stash them before updating via git."
            )
        self._set(state="downloading", progress=40, msg="Fetching latest changes from GitHub...")
        pull = subprocess.run(
            ["git", "pull", "--ff-only", "origin", "main"],
            cwd=str(self.app_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if pull.returncode != 0:
            raise RuntimeError((pull.stderr or pull.stdout or "git pull failed").strip())
        new_commit = _local_git_commit(self.app_dir)
        out_text = (pull.stdout or "").strip()
        already = "already up to date" in out_text.lower()
        self._set(
            local_commit=new_commit[:7] if new_commit else "",
            local_commit_full=new_commit,
            state="uptodate" if already else "updated",
            progress=100,
            restart_required=not already,
            msg=(
                f"Already up to date ({new_commit[:7]})"
                if already
                else f"Updated to {new_commit[:7]} — restart Launchpad to use the new version."
            ),
        )
        return self.info()

    def _update_via_zip(self, st: dict) -> dict:
        url = str(st.get("asset_url") or "")
        if not url.startswith("https://"):
            raise RuntimeError("No HTTPS download archive found on GitHub for this update")
        if st.get("source") == "release" and st.get("sha256"):
            expected_sha = st["sha256"]
        else:
            expected_sha = ""

        self._set(state="downloading", progress=20, msg=f"Downloading {st.get('asset_name') or 'update archive'}...")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        digest = hashlib.sha256()
        buf = io.BytesIO()
        with self.urlopen(req, timeout=60) as response:
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                buf.write(chunk)
                digest.update(chunk)
                if buf.tell() > MAX_ARCHIVE_BYTES:
                    raise RuntimeError("Downloaded archive exceeded safety size limit")
        if buf.tell() == 0:
            raise RuntimeError("Downloaded update archive was empty")
        actual_sha = digest.hexdigest().lower()
        self._set(state="verifying", progress=60, msg="Verifying archive...")
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError("Archive SHA-256 checksum mismatch (download may be corrupted)")

        buf.seek(0)
        with zipfile.ZipFile(buf) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            if not members:
                raise RuntimeError("Update archive contained no files")
            # Strip common GitHub top-level folder prefix (e.g. llama-launcher-main/)
            top_prefixes = {Path(m.filename).parts[0] for m in members if Path(m.filename).parts}
            strip_prefix = len(top_prefixes) == 1 and all(len(Path(m.filename).parts) > 1 for m in members)

            backup_dir = self.app_dir / "update-backups" / datetime.now().strftime("%Y%m%d-%H%M%S")
            backup_dir.mkdir(parents=True, exist_ok=True)
            self._set(state="updating", progress=80, msg="Applying update (preserving local config and models)...")

            updated_count = 0
            for member in members:
                parts = Path(member.filename).parts
                rel_parts = parts[1:] if strip_prefix else parts
                if not rel_parts or any(part in ("..", "") for part in rel_parts):
                    continue
                if rel_parts[0] in PRESERVED_NAMES:
                    continue
                target = (self.app_dir / Path(*rel_parts)).resolve()
                try:
                    target.relative_to(self.app_dir)
                except ValueError as exc:
                    raise RuntimeError(f"Unsafe path in update archive: {member.filename}") from exc
                if target.is_file():
                    backup_target = backup_dir / Path(*rel_parts)
                    backup_target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup_target)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp_target = target.with_name(target.name + ".update.tmp")
                with archive.open(member, "r") as src, tmp_target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp_target, target)
                updated_count += 1

        self._set(
            state="updated",
            progress=100,
            restart_required=True,
            msg=f"Updated {updated_count} files — restart Launchpad to use the new version.",
        )
        return self.info()
