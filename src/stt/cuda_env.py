"""Windows CUDA/cuDNN DLL directory bootstrapper for faster-whisper / CTranslate2.

Must be called before importing ``faster_whisper`` or ``ctranslate2`` so
pip-installed ``nvidia/*/bin`` wheels inside ``.venv/Lib/site-packages`` (and,
optionally, the system ``CUDA_PATH\\bin`` directory) are discoverable on Windows.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import site
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_DLL_HANDLES: list[object] = []
_REGISTERED_DIRS: set[str] = set()
_BOOTSTRAPPED = False

DIAGNOSTIC_CUDA_DLLS: tuple[str, ...] = (
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudnn64_9.dll",
)


@dataclass(frozen=True)
class CudaBootstrapResult:
    """Summary of DLL directories registered during bootstrapping."""

    added_dirs: tuple[Path, ...]
    skipped_already_done: bool = False


def _default_site_packages() -> list[Path]:
    """Return candidate site-packages directories for the active interpreter."""
    candidates: list[Path] = []
    venv_site = Path(sys.prefix) / "Lib" / "site-packages"
    if venv_site.is_dir():
        candidates.append(venv_site)
    try:
        for entry in site.getsitepackages():
            path = Path(entry)
            if path.is_dir():
                candidates.append(path)
    except AttributeError:
        pass
    try:
        user_site = Path(site.getusersitepackages())
        if user_site.is_dir():
            candidates.append(user_site)
    except (AttributeError, TypeError):
        pass

    deduped: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = os.path.normcase(str(path.resolve()))
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    return deduped


def discover_cuda_bin_dirs(
    site_packages: Iterable[Path] | None = None,
    *,
    include_cuda_path: bool = True,
) -> list[Path]:
    """Discover existing ``nvidia/*/bin`` and optional ``CUDA_PATH/bin`` folders."""
    roots = list(site_packages) if site_packages is not None else _default_site_packages()
    found: list[Path] = []
    seen: set[str] = set()

    def _add_if_dir(path: Path) -> None:
        if not path.is_dir():
            return
        key = os.path.normcase(str(path.resolve()))
        if key not in seen:
            seen.add(key)
            found.append(path)

    for root in roots:
        nvidia_root = root / "nvidia"
        if nvidia_root.is_dir():
            for child in sorted(nvidia_root.iterdir()):
                _add_if_dir(child / "bin")

    if include_cuda_path:
        cuda_path_env = os.environ.get("CUDA_PATH")
        if cuda_path_env:
            cuda_root = Path(cuda_path_env)
            _add_if_dir(cuda_root / "bin")
            _add_if_dir(cuda_root / "bin" / "x64")
        nvcc_path = shutil.which("nvcc")
        if nvcc_path:
            _add_if_dir(Path(nvcc_path).resolve().parent)

    return found


def _prepend_to_path(directory: str) -> None:
    """Prepend ``directory`` to ``PATH`` if not already present."""
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    norm_dir = os.path.normcase(directory)
    if any(os.path.normcase(p) == norm_dir for p in parts):
        return
    os.environ["PATH"] = directory + (os.pathsep + current if current else "")


def bootstrap_cuda_dlls(
    site_packages: Iterable[Path] | None = None,
    *,
    include_cuda_path: bool = True,
    force: bool = False,
) -> CudaBootstrapResult:
    """Register CUDA/cuDNN DLL directories on Windows.

    Safe and idempotent on all platforms. Never raises if CUDA libraries are absent
    so CPU ``int8`` mode continues working normally.
    """
    global _BOOTSTRAPPED

    use_global_cache = site_packages is None and include_cuda_path
    if use_global_cache and _BOOTSTRAPPED and not force:
        return CudaBootstrapResult(added_dirs=(), skipped_already_done=True)

    added: list[Path] = []
    add_dll_dir = getattr(os, "add_dll_directory", None)

    for directory in discover_cuda_bin_dirs(
        site_packages=site_packages,
        include_cuda_path=include_cuda_path,
    ):
        dir_str = str(directory.resolve())
        norm_key = os.path.normcase(dir_str)
        if norm_key in _REGISTERED_DIRS and not force:
            continue
        try:
            if callable(add_dll_dir):
                handle = add_dll_dir(dir_str)
                _DLL_HANDLES.append(handle)
            _prepend_to_path(dir_str)
            _REGISTERED_DIRS.add(norm_key)
            added.append(directory)
        except OSError:
            # Missing permissions or non-existent path; ignore so CPU fallback works.
            continue

    if use_global_cache:
        _BOOTSTRAPPED = True
    return CudaBootstrapResult(added_dirs=tuple(added), skipped_already_done=False)


def get_missing_cuda_dlls(dll_names: Iterable[str] = DIAGNOSTIC_CUDA_DLLS) -> list[str]:
    """Return names of CUDA/cuDNN runtime DLLs that fail to load on Windows."""
    if sys.platform != "win32":
        return []
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return []

    missing: list[str] = []
    for name in dll_names:
        try:
            win_dll(name)
        except OSError:
            missing.append(name)
    return missing
