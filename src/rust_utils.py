"""
Helpers for managing the compiled Rust extension.

This module is intentionally free of imports that would load the extension
itself; it only inspects filesystem state.
"""

from __future__ import annotations

from base64 import urlsafe_b64encode
from importlib import metadata
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import sysconfig
import time
import hashlib
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

LOCK_FILE = Path("passivbot-rust/.compile.lock")
LOCK_TIMEOUT = 3600  # seconds; timeout fails startup, it never permits stale Rust
LOCK_CHECK_INTERVAL = 0.25  # seconds
COMPILED_EXTENSION_NAME = "libpassivbot_rust"
PYTHON_MODULE_NAME = "passivbot_rust"
SOURCE_STAMP_SUFFIX = ".rust-src-sha256"
WHEEL_SOURCE_STAMP = "passivbot_cli/rust-source.sha256"
_LOCK_HANDLE = None


def _extension_suffixes() -> list[str]:
    # Prefer the exact interpreter suffix when available (e.g. `.cpython-312-darwin.so`),
    # but also include abi3/generic suffixes that importlib accepts. Abi3 wheels install as
    # `passivbot_rust.abi3.so`, which does not match the interpreter-specific EXT_SUFFIX.
    suffixes: list[str] = []
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if suffix:
        suffixes.append(suffix)
    suffixes.extend(getattr(importlib.machinery, "EXTENSION_SUFFIXES", ()))
    suffixes.extend((".so", ".pyd", ".dll", ".dylib", ".bundle", ".sl"))
    return list(dict.fromkeys(suffix.lstrip(".") for suffix in suffixes if suffix))


def _local_extension_candidates() -> list[Path]:
    exts = _extension_suffixes()
    out: list[Path] = []
    for ext in exts:
        out.extend(Path("src").glob(f"{PYTHON_MODULE_NAME}*.{ext}"))
    return out


def _installed_extension_candidates() -> list[Path]:
    exts = _extension_suffixes()
    out: list[Path] = []
    # The installed extension produced by `maturin develop` is typically a direct module in
    # `<site-packages>/passivbot_rust.*.so` (platform-specific), though some layouts may place
    # it under a package directory.
    for key in ("platlib", "purelib"):
        root = sysconfig.get_paths().get(key)
        if not root:
            continue
        root_path = Path(root)
        for ext in exts:
            out.extend(root_path.glob(f"{PYTHON_MODULE_NAME}*.{ext}"))
        pkg_dir = root_path / PYTHON_MODULE_NAME
        if not pkg_dir.exists():
            continue
        for ext in exts:
            out.extend(pkg_dir.glob(f"{PYTHON_MODULE_NAME}*.{ext}"))
    # Deduplicate (platlib/purelib often match).
    return list(dict.fromkeys(out))


def _target_extension_candidates() -> list[Path]:
    exts = _extension_suffixes()
    return [
        Path("passivbot-rust/target/release") / f"{COMPILED_EXTENSION_NAME}.{ext}".strip(".")
        for ext in exts
    ]


def compiled_extension_paths() -> List[Path]:
    """
    Return extension candidates in import-precedence order.

    When running `src/*.py` scripts, `src/` is typically first on `sys.path`, so a local
    `src/passivbot_rust*.so` will shadow an installed site-packages build.
    """
    return (
        _local_extension_candidates()
        + _installed_extension_candidates()
        + _target_extension_candidates()
    )


def _import_target_compiled_path() -> Optional[Path]:
    """
    Resolve the compiled artifact Python would import in the current process.

    This must work both for direct extension modules and for the package layout produced by
    `maturin develop`, where `find_spec("passivbot_rust")` resolves to `__init__.py` and the
    compiled extension lives alongside it.
    """
    spec = importlib.util.find_spec(PYTHON_MODULE_NAME)
    if spec is None:
        return None

    origin = getattr(spec, "origin", None)
    if origin and origin not in {"built-in", "frozen"}:
        origin_path = Path(origin)
        suffixes = {suffix.lower() for suffix in _extension_suffixes()}
        if any(str(origin_path).lower().endswith(f".{suffix}") for suffix in suffixes):
            return origin_path

    locations = list(getattr(spec, "submodule_search_locations", []) or [])
    if not locations:
        return None

    suffixes = _extension_suffixes()
    for location in locations:
        location_path = Path(location)
        for ext in suffixes:
            matches = [p for p in location_path.glob(f"{PYTHON_MODULE_NAME}*.{ext}") if p.exists()]
            if matches:
                return max(matches, key=lambda p: p.stat().st_mtime)
    return None


def _compiled_path_from_loaded_module() -> Optional[Path]:
    module = _loaded_native_module()
    if module is None:
        return None

    module_file = getattr(module, "__file__", None)
    if module_file and module_file not in {"built-in", "frozen"}:
        module_path = Path(module_file)
        suffixes = {suffix.lower() for suffix in _extension_suffixes()}
        if any(str(module_path).lower().endswith(f".{suffix}") for suffix in suffixes):
            return module_path

    return None


def _loaded_native_module():
    # Maturin uses a Python package that reexports the compiled submodule.
    module = sys.modules.get(PYTHON_MODULE_NAME)
    return getattr(module, PYTHON_MODULE_NAME, module)


def preferred_compiled_mtime() -> Optional[float]:
    """
    Mtime of the extension artifact that is *most likely* to be imported.

    Priority:
    1) `src/passivbot_rust*.so` (shadows everything when running `src/*.py`)
    2) installed site-packages `passivbot_rust/passivbot_rust*.so`
    3) `passivbot-rust/target/release/libpassivbot_rust.*`
    """
    import_target = _import_target_compiled_path()
    if import_target is not None and import_target.exists():
        return import_target.stat().st_mtime
    for group in (
        _local_extension_candidates(),
        _installed_extension_candidates(),
        _target_extension_candidates(),
    ):
        mtimes = [p.stat().st_mtime for p in group if p.exists()]
        if mtimes:
            return max(mtimes)
    return None

def preferred_compiled_path() -> Optional[Path]:
    """
    Path of the extension artifact that is *most likely* to be imported.

    Priority matches `preferred_compiled_mtime()`.
    """
    import_target = _import_target_compiled_path()
    if import_target is not None and import_target.exists():
        return import_target
    for group in (
        _local_extension_candidates(),
        _installed_extension_candidates(),
        _target_extension_candidates(),
    ):
        existing = [p for p in group if p.exists()]
        if existing:
            return max(existing, key=lambda p: p.stat().st_mtime)
    return None


def sha256_file(path: str | Path | None) -> Optional[str]:
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkout_rust_root() -> Optional[Path]:
    src = Path(__file__).resolve().parent
    root = src.parent / "passivbot-rust"
    if src.name == "src" and (root / "Cargo.toml").is_file():
        return root
    return None


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value
    )


def _embedded_source_fingerprint() -> Optional[str]:
    build_info = getattr(_loaded_native_module(), "runtime_build_info", None)
    if not callable(build_info):
        return None
    fingerprint = build_info().get("source_fingerprint")
    return fingerprint if _is_sha256(fingerprint) else None


def _verify_wheel_runtime_files(runtime_path: Optional[Path]) -> tuple[str, str]:
    """Verify the package-owned build stamp and binary against the wheel's RECORD."""
    try:
        distribution = metadata.distribution("passivbot")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Passivbot wheel metadata is missing; reinstall Passivbot.") from exc

    root = Path(distribution.locate_file("")).resolve()
    if Path(__file__).resolve() != root / "rust_utils.py" or runtime_path is None:
        raise RuntimeError("Could not resolve the installed Passivbot wheel and its Rust extension.")
    runtime_path = runtime_path.resolve()
    if not runtime_path.is_relative_to(root):
        raise RuntimeError("The loaded Rust extension is outside the installed Passivbot wheel.")

    record = {entry.as_posix(): entry for entry in distribution.files or ()}

    def verified_hash(relative_path):
        entry = record.get(relative_path)
        digest = sha256_file(root / relative_path)
        if (
            digest is None
            or entry is None
            or entry.hash is None
            or entry.hash.mode != "sha256"
            or urlsafe_b64encode(bytes.fromhex(digest)).decode("ascii").rstrip("=") != entry.hash.value
        ):
            raise RuntimeError(
                f"Installed Passivbot file {relative_path!r} does not match its wheel RECORD; "
                "reinstall Passivbot."
            )
        return digest

    artifact = verified_hash(runtime_path.relative_to(root).as_posix())
    verified_hash(WHEEL_SOURCE_STAMP)
    source = (root / WHEEL_SOURCE_STAMP).read_text(encoding="utf-8").strip()
    if not _is_sha256(source):
        raise RuntimeError("Invalid Rust source fingerprint in the installed Passivbot wheel.")
    return source, artifact


def collect_runtime_provenance() -> dict:
    preferred_path = preferred_compiled_path()
    preferred_str = str(preferred_path) if preferred_path is not None else None
    preferred_hash = sha256_file(preferred_str)
    runtime_path = None
    runtime_hash = None
    runtime_mtime = None
    runtime_stamp = None
    module_loaded = False
    module_name = PYTHON_MODULE_NAME
    module = sys.modules.get(module_name)
    if module is not None:
        module_loaded = True
        runtime_compiled = _compiled_path_from_loaded_module()
        runtime_path = str(runtime_compiled) if runtime_compiled is not None else None
        runtime_hash = sha256_file(runtime_path)
        if runtime_compiled is not None:
            runtime_stamp = _embedded_source_fingerprint() or read_source_stamp(runtime_compiled)
        try:
            runtime_mtime = Path(runtime_path).stat().st_mtime if runtime_path else None
        except OSError:
            runtime_mtime = None
    preferred_mtime = None
    try:
        preferred_mtime = Path(preferred_str).stat().st_mtime if preferred_str else None
    except OSError:
        preferred_mtime = None
    return {
        "module_name": module_name,
        "module_loaded": module_loaded,
        "runtime_module_path": runtime_path,
        "runtime_module_sha256": runtime_hash,
        "runtime_module_mtime": runtime_mtime,
        "runtime_module_source_stamp": runtime_stamp,
        "preferred_compiled_path": preferred_str,
        "preferred_compiled_sha256": preferred_hash,
        "preferred_compiled_mtime": preferred_mtime,
        "runtime_matches_preferred": (
            runtime_hash is not None and preferred_hash is not None and runtime_hash == preferred_hash
        ),
        "pid": os.getpid(),
    }


def latest_compiled_mtime(paths: Iterable[Path]) -> Optional[float]:
    mtimes = [p.stat().st_mtime for p in paths if p.exists()]
    return max(mtimes) if mtimes else None


def _tracked_source_files(root: Path = Path("passivbot-rust")) -> list[Path]:
    tracked_files: list[Path] = []
    for name in ("Cargo.toml", "Cargo.lock"):
        file_path = root / name
        if file_path.is_file():
            tracked_files.append(file_path)
    tracked_files.extend(path for path in root.glob("*.rs") if path.suffix == ".rs" and path.is_file())
    src_root = root / "src"
    if src_root.exists():
        for pattern in ("*.rs", "*.metal"):
            tracked_files.extend(
                path for path in src_root.rglob(pattern) if path.suffix == pattern[1:] and path.is_file()
            )
    return sorted(tracked_files, key=lambda path: path.relative_to(root).as_posix())


def latest_source_mtime(root: Path = Path("passivbot-rust")) -> Optional[float]:
    """
    Return the latest mtime of inputs that should trigger a rebuild.

    Notes:
    - Avoid scanning `target/` since build artifacts may contain generated `.rs` files and
      can cause perpetual "stale" detection.
    """
    mtimes: list[float] = []
    for file_path in _tracked_source_files(root):
        try:
            mtimes.append(file_path.stat().st_mtime)
        except OSError:
            continue
    return max(mtimes) if mtimes else None


def source_fingerprint(root: Path = Path("passivbot-rust")) -> Optional[str]:
    tracked_files = _tracked_source_files(root)
    if not tracked_files:
        return None
    digest = hashlib.sha256()
    for path in tracked_files:
        rel = path.relative_to(root)
        digest.update(rel.as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def is_stale(compiled_mtime: Optional[float], source_mtime: Optional[float]) -> bool:
    if compiled_mtime is None:
        return True
    if source_mtime is None:
        return False
    return compiled_mtime < source_mtime


def source_stamp_path(compiled_path: Path) -> Path:
    return compiled_path.with_name(f"{compiled_path.name}{SOURCE_STAMP_SUFFIX}")


def read_source_stamp(compiled_path: Path) -> Optional[str]:
    stamp_path = source_stamp_path(compiled_path)
    try:
        if stamp_path.exists():
            return stamp_path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None
    return None


def write_source_stamp(compiled_path: Path, fingerprint: str) -> None:
    stamp_path = source_stamp_path(compiled_path)
    stamp_path.write_text(f"{fingerprint}\n", encoding="utf-8")


def extension_needs_rebuild(
    compiled_path: Optional[Path],
    source_mtime: Optional[float],
    fingerprint: Optional[str],
) -> bool:
    if compiled_path is None or not compiled_path.exists():
        return True
    stamp = read_source_stamp(compiled_path)
    if fingerprint is not None and stamp is not None:
        return stamp != fingerprint
    if is_stale(compiled_path.stat().st_mtime, source_mtime):
        return True
    if fingerprint is None:
        return False
    return stamp != fingerprint


def _lock_file_nonblocking(handle) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def acquire_lock(
    lock_file: Path = LOCK_FILE,
    timeout: Optional[float] = LOCK_TIMEOUT,
    *,
    wait_message: Optional[str] = None,
) -> bool:
    global _LOCK_HANDLE
    if _LOCK_HANDLE is not None:
        return True
    start = time.time()
    logged_wait = False
    try:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_file.open("a+", encoding="utf-8")
    except OSError:
        return False

    while True:
        try:
            _lock_file_nonblocking(handle)
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()}\n")
            handle.flush()
            _LOCK_HANDLE = handle
            return True
        except OSError:
            if wait_message is not None and not logged_wait:
                print(wait_message)
                logged_wait = True
            if timeout is not None and time.time() - start > timeout:
                try:
                    handle.close()
                except OSError:
                    pass
                return False
            time.sleep(LOCK_CHECK_INTERVAL)


def release_lock(lock_file: Path = LOCK_FILE) -> None:
    global _LOCK_HANDLE
    handle = _LOCK_HANDLE
    _LOCK_HANDLE = None
    if handle is None:
        return
    try:
        _unlock_file(handle)
    except OSError:
        pass
    try:
        handle.close()
    except OSError:
        pass


def stamp_compiled_extensions(
    fingerprint: Optional[str],
    paths: Optional[Sequence[Path]] = None,
) -> None:
    if fingerprint is None:
        return
    if paths is None:
        preferred = preferred_compiled_path()
        paths = [] if preferred is None else [preferred]
    for compiled_path in paths:
        if not compiled_path.exists():
            continue
        try:
            write_source_stamp(compiled_path, fingerprint)
        except OSError:
            continue


def prune_shadowing_local_extensions() -> None:
    """
    Remove local `src/passivbot_rust*.so` copies when an installed build exists.

    The canonical runtime artifact is the editable-install output in site-packages. A local copied
    extension in `src/` can shadow that build when `src/` is first on `sys.path`, which is exactly
    how stale-extension confusion happens in this repo.
    """
    installed = [p for p in _installed_extension_candidates() if p.exists()]
    if not installed:
        return
    for local in _local_extension_candidates():
        try:
            if local.exists():
                local.unlink()
            source_stamp_path(local).unlink(missing_ok=True)
        except OSError:
            continue


def maturin_develop_command() -> list[str]:
    if importlib.util.find_spec("maturin") is not None:
        return [sys.executable, "-m", "maturin", "develop", "--release", "--locked"]

    suffix = ".exe" if os.name == "nt" else ""
    venv_maturin = Path(sys.executable).with_name(f"maturin{suffix}")
    if venv_maturin.exists():
        return [str(venv_maturin), "develop", "--release", "--locked"]

    return ["maturin", "develop", "--release", "--locked"]


def maturin_env() -> dict[str, str]:
    env = os.environ.copy()
    fingerprint = source_fingerprint()
    if fingerprint is not None:
        env["PASSIVBOT_RUST_SOURCE_FINGERPRINT"] = fingerprint
    prefix = Path(sys.prefix)
    base_prefix = Path(getattr(sys, "base_prefix", sys.prefix))
    if prefix != base_prefix:
        env["VIRTUAL_ENV"] = str(prefix)
        bin_dir = prefix / ("Scripts" if os.name == "nt" else "bin")
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    return env


def recompile_rust() -> bool:
    try:
        start = time.time()
        result = subprocess.run(  # noqa: S603,S607
            maturin_develop_command(),
            cwd="passivbot-rust",
            check=True,
            capture_output=True,
            text=True,
            env=maturin_env(),
        )
        elapsed = time.time() - start
        print(result.stdout)
        print(f"Rust extension rebuild finished in {elapsed:.2f}s")
        prune_shadowing_local_extensions()
        compiled_path = preferred_compiled_path()
        if compiled_path is not None and compiled_path.exists():
            try:
                if compiled_path.stat().st_mtime >= start - 1.0:
                    stamp_compiled_extensions(source_fingerprint(), paths=[compiled_path])
            except OSError:
                pass
        return True
    except subprocess.CalledProcessError as e:
        print(e.stderr)
        return False
    except Exception as e:
        print(f"Unexpected error during Rust compile: {e}")
        return False


def check_and_maybe_compile(
    *,
    skip: bool = False,
    force: bool = False,
    fail_on_stale: bool = False,
) -> None:
    """
    Ensure the Rust extension exists and is up to date.

    This must be called before importing passivbot_rust.
    """
    if skip:
        return

    if _checkout_rust_root() is None:
        if force:
            raise RuntimeError("Rebuild the Passivbot wheel to replace its Rust extension.")
        _verify_wheel_runtime_files(_import_target_compiled_path())
        return

    if "passivbot_rust" in sys.modules:
        # Already loaded in this process; if caller insists on force/fail, error out.
        if force or fail_on_stale:
            raise RuntimeError("passivbot_rust is already imported; restart required.")
        print("passivbot_rust already imported; using existing binary.")
        return

    # Prefer the editable-install artifact in site-packages and delete shadowing local copies.
    prune_shadowing_local_extensions()

    source_mtime = latest_source_mtime()
    fingerprint = source_fingerprint()
    compiled_path = preferred_compiled_path()
    stale = extension_needs_rebuild(compiled_path, source_mtime, fingerprint)

    needs_compile = force or stale
    if fail_on_stale and stale:
        raise RuntimeError("Rust extension is stale; rebuild required (fail-on-stale enabled).")
    if not needs_compile:
        return

    if compiled_path is None:
        wait_message = "Rust extension missing; waiting for compile lock..."
    elif stale:
        wait_message = "Rust extension is stale; waiting for compile lock..."
    elif force:
        wait_message = "Rust extension rebuild forced; waiting for compile lock..."
    else:
        wait_message = "Rust extension rebuild requested; waiting for compile lock..."

    if not acquire_lock(wait_message=wait_message):
        raise RuntimeError("Timed out waiting for Rust compile lock.")
    try:
        prune_shadowing_local_extensions()
        source_mtime = latest_source_mtime()
        fingerprint = source_fingerprint()
        compiled_path = preferred_compiled_path()
        stale = extension_needs_rebuild(compiled_path, source_mtime, fingerprint)
        if not (force or stale):
            print("Rust extension was rebuilt by another process; continuing.")
            return
        if compiled_path is None:
            print("Rust extension missing; acquired compile lock; compiling...")
        elif stale:
            print("Rust extension is stale; acquired compile lock; recompiling...")
        elif force:
            print("Rust extension rebuild forced; acquired compile lock; recompiling...")
        if not recompile_rust():
            raise RuntimeError("Rust compilation failed.")
    finally:
        release_lock()

    # Re-check staleness after compile
    prune_shadowing_local_extensions()
    compiled_path = preferred_compiled_path()
    if extension_needs_rebuild(compiled_path, latest_source_mtime(), source_fingerprint()):
        raise RuntimeError("Rust extension appears stale even after recompilation; check build.")


def sync_installed_extension_into_src() -> None:
    """
    Deprecated compatibility shim.

    The robust fix for stale-extension shadowing is to remove local `src/passivbot_rust*.so`
    copies entirely and rely on the installed editable build in site-packages.
    """
    prune_shadowing_local_extensions()


def verify_loaded_runtime_extension(*, fingerprint: Optional[str] = None) -> dict:
    """
    Verify the loaded extension against its checkout sources or installed wheel.

    This should be called after importing `passivbot_rust` in long-lived command entrypoints.
    """
    checkout_root = _checkout_rust_root()
    if fingerprint is None and checkout_root is not None:
        fingerprint = source_fingerprint(checkout_root)

    module = sys.modules.get(PYTHON_MODULE_NAME)
    runtime_path = _compiled_path_from_loaded_module()
    if runtime_path is None and module is not None:
        # Test environments frequently install a lightweight stub module under this name.
        if not hasattr(module, "__path__") and not getattr(module, "__file__", None):
            return {
                "runtime_compiled_path": None,
                "runtime_compiled_sha256": None,
                "runtime_compiled_source_stamp": None,
                "expected_source_fingerprint": fingerprint,
                "skipped": "stub_module",
            }
    if runtime_path is None or not runtime_path.exists():
        raise RuntimeError("Loaded Rust extension path could not be resolved.")

    if checkout_root is None:
        source, artifact = _verify_wheel_runtime_files(runtime_path)
        if source != _embedded_source_fingerprint() or fingerprint not in (None, source):
            raise RuntimeError(
                "Loaded Rust extension does not match the installed wheel's source fingerprint; "
                "restart with a verified Passivbot installation."
            )
        return {
            "runtime_compiled_path": str(runtime_path),
            "runtime_compiled_sha256": artifact,
            "runtime_compiled_source_stamp": source,
            "expected_source_fingerprint": source,
        }

    stamp = _embedded_source_fingerprint() or read_source_stamp(runtime_path)
    if fingerprint is not None and stamp is not None and stamp != fingerprint:
        raise RuntimeError(
            "Loaded Rust extension does not match current Rust sources; restart after rebuild."
        )
    if fingerprint is not None and stamp is None and is_stale(
        runtime_path.stat().st_mtime, latest_source_mtime(checkout_root)
    ):
        raise RuntimeError(
            "Loaded Rust extension has no source fingerprint stamp and appears stale."
        )

    return {
        "runtime_compiled_path": str(runtime_path),
        "runtime_compiled_sha256": sha256_file(runtime_path),
        "runtime_compiled_source_stamp": stamp,
        "expected_source_fingerprint": fingerprint,
    }
