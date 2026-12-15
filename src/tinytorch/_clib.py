"""Build and load TinyTorch's C sources with the system C compiler, through ctypes.

The first call compiles `csrc/<name>.c` into a shared library in a cache directory
(`$TINYTORCH_CACHE` or `~/.cache/tinytorch`), keyed by a hash of the source and flags, so
editing the C file triggers a rebuild. No pybind11, no setup.py extension: just `cc`.

If no compiler is found, `load()` raises `CLibError` and callers fall back to NumPy.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

CSRC = Path(__file__).parent / "csrc"

_BASE_FLAGS = ["-O3", "-fPIC", "-shared", "-pthread", "-std=c11", "-ffp-contract=fast"]
# Tried in order: the first that compiles wins. -march/-mcpu=native turns on AVX2/FMA or
# the best NEON the build machine has; the last entry is a portable fallback.
_ARCH_FLAGS = [["-march=native"], ["-mcpu=native"], []]

_loaded: dict[str, ctypes.CDLL] = {}


class CLibError(RuntimeError):
    pass


def _cache_dir() -> Path:
    root = os.environ.get("TINYTORCH_CACHE") or Path.home() / ".cache" / "tinytorch"
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _compiler() -> str:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise CLibError("no C compiler found (set CC or install gcc/clang)")
    return cc


def _suffix() -> str:
    return ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"


def load(name: str) -> ctypes.CDLL:
    """Compile (if needed) and load csrc/<name>.c. Cached per process and on disk."""
    if name in _loaded:
        return _loaded[name]
    src = CSRC / f"{name}.c"
    if not src.exists():
        raise CLibError(f"missing C source {src}")
    cc = _compiler()
    code = src.read_bytes()
    errors = []
    for arch in _ARCH_FLAGS:
        flags = _BASE_FLAGS + arch
        key = hashlib.sha1(code + " ".join([cc, *flags, platform.machine()]).encode())
        out = _cache_dir() / f"{name}-{key.hexdigest()[:12]}{_suffix()}"
        if not out.exists():
            tmp = out.with_suffix(f".{os.getpid()}.tmp")
            proc = subprocess.run(
                [cc, *flags, str(src), "-o", str(tmp), "-lm"], capture_output=True, text=True
            )
            if proc.returncode != 0:
                errors.append(proc.stderr.strip())
                continue
            os.replace(tmp, out)  # atomic: parallel test workers never see half a file
        lib = ctypes.CDLL(str(out))
        _loaded[name] = lib
        return lib
    raise CLibError(f"could not compile {src}:\n" + "\n---\n".join(errors))
