"""Makes "Local Model Launchpad.exe", so Windows lists Launchpad by its own name and icon, not as pythonw.exe.

It's a copy of your Python's own pythonw.exe with Launchpad's name, version and icon, in .launchpad\\Scripts next to the
Python DLLs it needs. A pyvenv.cfg points it at your Python for everything else, the way a virtual environment does.
Nothing is downloaded and your Python is never changed. start-launchpad.ps1 runs this at each start, so a Python update
is picked up, and uses plain pythonw.exe if it fails:
    python ownexe.py
The exit code is 0 only if the exe exists and was tried. To undo it, delete the .launchpad folder.
"""
import ctypes
import filecmp
import glob
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes as wt


HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.environ.get("LAUNCHPAD_OWNEXE_ENV") or os.path.join(HERE, ".launchpad")
NAME = "Local Model Launchpad.exe"
RT_ICON, RT_GROUP_ICON, RT_VERSION = 3, 14, 16

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ENUMNAMES = ctypes.WINFUNCTYPE(wt.BOOL, wt.HMODULE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ssize_t)
ENUMLANGS = ctypes.WINFUNCTYPE(wt.BOOL, wt.HMODULE, ctypes.c_void_p, ctypes.c_void_p, wt.WORD, ctypes.c_ssize_t)
k32.LoadLibraryExW.argtypes, k32.LoadLibraryExW.restype = [wt.LPCWSTR, wt.HANDLE, wt.DWORD], wt.HMODULE
k32.FreeLibrary.argtypes = [wt.HMODULE]
k32.EnumResourceNamesW.argtypes = [wt.HMODULE, ctypes.c_void_p, ENUMNAMES, ctypes.c_ssize_t]
k32.EnumResourceLanguagesW.argtypes = [wt.HMODULE, ctypes.c_void_p, ctypes.c_void_p, ENUMLANGS, ctypes.c_ssize_t]
k32.BeginUpdateResourceW.argtypes, k32.BeginUpdateResourceW.restype = [wt.LPCWSTR, wt.BOOL], wt.HANDLE
k32.UpdateResourceW.argtypes = [wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, wt.WORD, ctypes.c_char_p, wt.DWORD]
k32.EndUpdateResourceW.argtypes = [wt.HANDLE, wt.BOOL]


def _check(ok):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return ok


def _version_info(ver):
    """A VS_VERSIONINFO resource (US English, Unicode)."""
    def pad(b):
        return b + b"\0" * (-len(b) % 4)

    def block(key, value=b"", text=False, kids=()):
        head = pad(b"\0" * 6 + (key + "\0").encode("utf-16-le"))
        body = head + value
        for k in kids:
            body = pad(body) + k
        return struct.pack("<HHH", len(body), len(value) // 2 if text else len(value), int(text)) + body[6:]

    n = ([int(x) for x in ver.split(".")] + [0, 0, 0, 0])[:4]
    ms, ls = n[0] << 16 | n[1], n[2] << 16 | n[3]
    fixed = struct.pack("<13I", 0xFEEF04BD, 0x10000, ms, ls, ms, ls, 0x3F, 0, 0x40004, 1, 0, 0, 0)
    strings = [("FileDescription", "Local Model Launchpad"), ("ProductName", "Local Model Launchpad"), ("FileVersion", ver), ("ProductVersion", ver),
               ("InternalName", "Local Model Launchpad"), ("OriginalFilename", NAME),
               ("Comments", "Python's pythonw.exe with Launchpad's name and icon"),
               ("LegalCopyright", "Python: (c) Python Software Foundation")]
    table = block("040904B0", kids=[block(k, (v + "\0").encode("utf-16-le"), True) for k, v in strings])
    return block("VS_VERSION_INFO", fixed, kids=[
        block("StringFileInfo", kids=[table]),
        block("VarFileInfo", kids=[block("Translation", struct.pack("<HH", 0x409, 1200))])])


def _drop_signature(path):
    """Python's signature can't match the changed file, and a broken one looks worse to Windows than none."""
    with open(path, "r+b") as f:
        d = f.read()
        pe = struct.unpack_from("<I", d, 0x3C)[0]
        opt = pe + 24
        entry = opt + (112 if struct.unpack_from("<H", d, opt)[0] == 0x20B else 96) + 4 * 8  # security directory
        off, size = struct.unpack_from("<II", d, entry)
        if off:
            f.seek(entry)
            f.write(b"\0" * 8)
            if off + size >= len(d):
                f.truncate(off)


def _old_resources(path):
    """(type, name, language) of the icons and version info already in the file. Names there are all numbers."""
    found = []
    mod = _check(k32.LoadLibraryExW(path, None, 0x22))  # as a data file only
    try:
        for typ in (RT_ICON, RT_GROUP_ICON, RT_VERSION):
            names = []
            k32.EnumResourceNamesW(mod, typ, ENUMNAMES(lambda m, t, n, p: names.append(n) or True), 0)
            for name in names:
                if name and name < 0x10000:
                    k32.EnumResourceLanguagesW(mod, typ, name, ENUMLANGS(
                        lambda m, t, n, lang, p: found.append((typ, name, lang)) or True), 0)
    finally:
        k32.FreeLibrary(mod)
    return found


def _brand(path):
    _drop_signature(path)
    old = _old_resources(path)
    with open(os.path.join(HERE, "static", "launchpad.ico"), "rb") as f:
        ico = f.read()
    count = struct.unpack_from("<H", ico, 4)[0]
    group, images = struct.pack("<HHH", 0, 1, count), []
    for i in range(count):
        size, off = struct.unpack_from("<II", ico, 6 + 16 * i + 8)
        group += ico[6 + 16 * i:6 + 16 * i + 12] + struct.pack("<H", i + 1)
        images.append(ico[off:off + size])
    h = _check(k32.BeginUpdateResourceW(path, False))
    try:
        for typ, name, lang in old:
            _check(k32.UpdateResourceW(h, typ, name, lang, None, 0))
        for typ, name, data in ([(RT_ICON, i + 1, d) for i, d in enumerate(images)] +
                                [(RT_GROUP_ICON, 1, group), (RT_VERSION, 1, _version_info(platform.python_version()))]):
            _check(k32.UpdateResourceW(h, typ, name, 0x409, data, len(data)))
    except Exception:
        k32.EndUpdateResourceW(h, True)
        raise
    _check(k32.EndUpdateResourceW(h, False))


def _write_if_changed(path, text):
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return False
    except (OSError, UnicodeDecodeError):
        pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return True


def make(env=ENV):
    """Create or refresh the exe from the Python that runs this. Returns True if something changed."""
    base = sys.base_prefix  # the real installation, also when this runs from a virtual environment
    scripts = os.path.join(env, "Scripts")
    pythonw = os.path.join(base, "pythonw.exe")
    want = {os.path.basename(p): p for p in glob.glob(os.path.join(base, "python3*.dll")) +
            glob.glob(os.path.join(base, "vcruntime*.dll"))}
    if not any(n.lower() == "python%d%d.dll" % sys.version_info[:2] for n in want):
        raise RuntimeError("no Python DLL in %s" % base)
    os.makedirs(scripts, exist_ok=True)
    changed = False
    with tempfile.TemporaryDirectory(prefix="launchpad-exe-") as tmp:
        new = os.path.join(tmp, NAME)
        for attempt in range(5):  # a virus scanner can hold a fresh exe for a moment
            try:
                shutil.copyfile(pythonw, new)
                _brand(new)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.4)
        want[NAME] = new  # last, so the exe never appears without its DLLs
        for name, src in want.items():
            dst = os.path.join(scripts, name)
            if os.path.exists(dst) and filecmp.cmp(src, dst, shallow=False):
                continue
            shutil.copyfile(src, dst + ".new")
            os.replace(dst + ".new", dst)
            changed = True
    changed |= _write_if_changed(os.path.join(env, "pyvenv.cfg"), "home = %s\ninclude-system-site-packages = false\nversion = %s\n"
                                 % (base, platform.python_version()))
    # Conda keeps the DLLs that ctypes and ssl need in Library\\bin, which only its own python.exe looks in.
    changed |= _write_if_changed(
        os.path.join(env, "Lib", "site-packages", "conda_dlls.pth"),
        'import os, sys; d = os.path.join(sys.base_prefix, "Library", "bin"); os.path.isdir(d) and os.add_dll_directory(d)\n')
    return changed


def works(env=ENV):
    """Try the exe with the standard library parts Launchpad needs."""
    try:
        return subprocess.run([os.path.join(env, "Scripts", NAME), "-c", "import ctypes, ssl, tomllib, http.server, tkinter"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def main():
    # ascii(): a path the console can't show must not stop this
    try:
        print("%s %s" % (NAME, "made" if make() else "is up to date"))
    except (OSError, RuntimeError) as error:  # also when Launchpad is running and Windows holds its files
        print("%s not refreshed: %s" % (NAME, ascii(str(error))))
    return 0 if works() else 1


if __name__ == "__main__":
    sys.exit(main())
