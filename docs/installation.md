# Installing Passivbot

This guide collects all steps (and common pitfalls) for setting up Passivbot on a fresh machine. For quick instructions see the README; this file adds the missing detail when things go wrong.

## 1. Prerequisites

- **Python 3.12 or 3.14** – Earlier versions and Python 3.13 are not supported. On Debian/Ubuntu
  systems whose default interpreter is a supported version, install it and its build headers with
  `sudo apt install python3 python3-venv python3-dev`. Otherwise install a supported newer
  interpreter and note its executable name, such as `python3.14`.
- **Rust toolchain** – Install [rustup](https://rustup.rs/) to use the repository's pinned toolchain.
  From the checkout root, verify it with `rustc --version` and `cargo --version`.
- **C build tools** – Ubuntu/Debian: `sudo apt install build-essential`. macOS: Xcode command-line tools (`xcode-select --install`).
- **Virtual environment** – Strongly recommended so dependencies do not leak into the system interpreter.

## 2. Clone & create venv

```bash
git clone https://github.com/enarjord/passivbot.git
cd passivbot

# Select the supported interpreter you installed.
PYTHON_BIN=python3.14
"$PYTHON_BIN" --version
"$PYTHON_BIN" -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
python --version
```

A plain clone checks out the default branch. To evaluate the v9 branch explicitly, add
`--branch v9` to the clone command. Select a development revision or
[tagged release](releases.md) before installing, then read the guide at that revision.

Replace `python3.14` with `python3.12` as needed. Do not assume the system `python3` changed when
a versioned interpreter was installed alongside it.

## 3. Install Passivbot

Choose the install profile that matches the machine:

- **Live-only VPS**: `python3 -m pip install -e .`
- **Backtesting / optimization / research**: `python3 -m pip install -e ".[full]"`
- **Contributing / docs / linting**: `python3 -m pip install -e ".[dev]"`

Typical live-only install:

```bash
python3 -m pip install -U pip
python3 -m pip install -e .
```

## 4. Build the Rust extension

Editable installation builds the Rust extension against the checked-in Cargo lockfile.
For Rust development or a suspected stale binary, follow the
[locked rebuild and verification procedure](ai/runbooks/rust_extension.md#rebuild-and-verify)
from the checkout root with the intended environment active.

The Rust crate's default features include `abi3-py312`, so one extension build
targets the stable Python 3.12 ABI and remains loadable by newer supported
interpreters, including Python 3.14. Native wheels use the `cp312-abi3` tag.
Do not use `--no-default-features` to test
the supported installation path: that disables the ABI3 compatibility feature.

Common errors:

- `error: linker cc not found` → install build tools: `sudo apt install build-essential`. On macOS ensure Xcode CLT is installed.
- `No such command 'maturin'` → re-run `pip install -r requirements-rust.txt`.
- `failed to run custom build command … cc not found` on WSL/Ubuntu → install the compiler and
  Python headers (`sudo apt install build-essential python3-dev`).
- `failed to parse manifest ... feature edition2024 is required` → make sure the checkout's
  pinned Rust toolchain is active. A distro Cargo or a Rustup override can select a different version.
  See [Rust build troubleshooting](troubleshooting.md#rust-build-fails-with-feature-edition2024-is-required).

## 5. Verify the install

```bash
python3 -c "import passivbot_rust; print(passivbot_rust.__file__)"
passivbot --version
passivbot -h
```

The import check loads the compiled Rust extension without starting a bot or contacting an
exchange. It catches a missing extension or an ABI/shared-library loading failure; root CLI help
and version output alone do not load the extension.

Contributors who installed the `[dev]` profile can also run `pytest -q`. Pytest is not included
in the live-only or `[full]` profiles; running the test suite is not required to verify a live-only
installation.

For backtesting and optimization environments, also verify:

```bash
passivbot backtest -h
passivbot optimize -h
```

If the import check fails, check the active venv and reinstall your selected profile. The printed
path should point into the intended environment. Use the
[extension runbook](ai/runbooks/rust_extension.md#rebuild-and-verify) to verify source identity.

## 6. Keeping it up to date

Before updating a deployed checkout, read the target revision's
[release and upgrade notes](releases.md). Keep the working revision, environment, launch command,
and compatible configuration available for rollback. For a v8-to-v9 upgrade, prepare and test
the new installation and migrated configuration separately before switching the live runtime.
Follow the [v9 upgrade checklist](release_notes_v9.0.0.md#upgrade-from-v8) and
[migration guide](v8_to_v9_migration.md) for supported inputs and qualification.

For an in-place update on a clean tracking checkout after reviewing compatibility, reactivate
the environment and reinstall the profile you use.

```bash
source venv/bin/activate
git pull --ff-only
python3 -m pip install -e .            # live-only refresh
# or: python3 -m pip install -e ".[full]"  # full research/runtime refresh
# or: python3 -m pip install -e ".[dev]"   # contributor refresh
```

A detached tagged checkout stays at its selected release. Select the intended new tag or
development branch before reinstalling.

If linker errors appear after an OS update, reinstall or use the
[locked rebuild procedure](ai/runbooks/rust_extension.md#rebuild-and-verify).

## 7. Special environments

- **Docker / hosted containers** – Use `Dockerfile_live` for the canonical live image. It installs the compiled extension and starts through the `passivbot live` wrapper contract documented in [container_deployment.md](container_deployment.md). Railway and similar hosts should reuse that same image/env contract instead of maintaining platform-specific configs.
- **Windows** – WSL2 (Ubuntu) is the recommended route; native Windows lacks some dependency support.
- **ARM (Raspberry Pi / AWS Graviton)** – Works, but builds are slower; make sure your Rust toolchain targets the correct architecture.

## 8. Troubleshooting checklist

| Symptom | Fix |
|---------|-----|
| `ModuleNotFoundError: passivbot_rust…` | Activate the intended venv and reinstall the selected profile. |
| `passivbot optimize requires the full Passivbot install` | Install the full profile: `python3 -m pip install -e ".[full]"`. |
| `venv/bin/passivbot ...` works but `passivbot ...` behaves differently | Run `command -v passivbot`, then refresh shell command lookup with `hash -r` and, if your shell supports it, `rehash`. |
| `linker cc not found` / `cannot find crt1.o` | Install build-essential + `python3-dev`. |
| `rustup: command not found` | Install Rust via https://rustup.rs/. |
| `feature edition2024 is required` during the Rust build | Use the toolchain pinned in `rust-toolchain.toml`. |
| `python3 -m pip install … failed due to SSL` | Update `certifi` or set `PIP_CERT` if corporate proxies intercept TLS. |
| `maturin develop` can’t find Python | Ensure you run it inside the venv (`which python` should point to `venv/bin/python`). |
| `TypeError: unsupported operand type(s) for |: ...` | You are running an unsupported Python version; install Python 3.12 or 3.14 and recreate the venv with that interpreter. |

For more detail, see [docs/troubleshooting.md](troubleshooting.md).

For a public issue, include the source revision, OS and architecture, exact command with private
paths removed, and a sanitized error excerpt or a reproduction with synthetic data. Runtime
logs, monitor artifacts, credentials, and private configurations are operator data.
