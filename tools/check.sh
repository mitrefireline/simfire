#!/usr/bin/env bash
# The gate: run before calling any change done. See AGENTS.md.
#
#   tools/check.sh          full gate: Rust fmt/clippy/tests, build the extension, ruff, pytest
#   tools/check.sh --fast   skip the extension build and pytest (Rust + ruff only)
#   tools/check.sh --web    also build the viewer and run tools/web_smoke.py in headless
#                           Chromium (opt-in: needs Playwright via uv and a Chromium download
#                           on first use; combine with --fast)
#
# Prints one line per step and a summary. Exits non-zero if any step fails.
set -uo pipefail

cd "$(dirname "$0")/.."

FAST=0
WEB=0
for arg in "$@"; do
    case "$arg" in
        --fast) FAST=1 ;;
        --web) WEB=1 ;;
        *) echo "usage: tools/check.sh [--fast] [--web]" >&2; exit 2 ;;
    esac
done

# rustup's proxies aren't always on PATH (e.g. Homebrew's rustup); try the usual locations.
if ! command -v cargo >/dev/null 2>&1; then
    for d in /opt/homebrew/opt/rustup/bin "$HOME/.cargo/bin" "$HOME"/.rustup/toolchains/stable-*/bin; do
        if [[ -x "$d/cargo" ]]; then PATH="$d:$PATH"; break; fi
    done
fi
command -v cargo >/dev/null 2>&1 || { echo "FAIL: cargo not found" >&2; exit 2; }
command -v uv >/dev/null 2>&1 || { echo "FAIL: uv not found" >&2; exit 2; }

# simfire-py links against Python; point PyO3 at the project venv outside maturin.
[[ -x .venv/bin/python ]] && export PYO3_PYTHON="${PYO3_PYTHON:-$PWD/.venv/bin/python}"

failed=()
log=$(mktemp -t simfire-check.XXXXXX)
trap 'rm -f "$log"' EXIT

step() {
    local name=$1; shift
    if "$@" >"$log" 2>&1; then
        printf '  ok    %s\n' "$name"
    else
        printf '  FAIL  %s\n' "$name"
        tail -n 30 "$log" | sed 's/^/        /'
        failed+=("$name")
    fi
}

echo "== Rust"
step "cargo fmt --check"   cargo fmt --all --check
step "cargo clippy"        cargo clippy --workspace --all-targets -- -D warnings
step "cargo test"          cargo test --release -p simfire-core -p simfire-wasm
grep -E '^test result' "$log" | awk '{p+=$4; f+=$6} END {printf "        rust tests: %d passed, %d failed\n", p, f}'

echo "== Python"
step "ruff check"          uv run --no-sync ruff check python tests tools
step "ruff format --check" uv run --no-sync ruff format --check python tests tools

if (( FAST )); then
    echo "  skip  extension build + pytest (--fast)"
else
    step "rebuild extension" uv sync --all-extras --reinstall-package simfire
    # pytest exits 5 when it collects nothing; say so instead of passing quietly.
    uv run --no-sync pytest -q -m "not network" >"$log" 2>&1
    rc=$?
    if (( rc == 0 )); then
        printf '  ok    pytest (%s)\n' "$(tail -n 1 "$log")"
    elif (( rc == 5 )); then
        printf '  WARN  pytest collected no tests\n'
    else
        printf '  FAIL  pytest\n'; tail -n 30 "$log" | sed 's/^/        /'
        failed+=("pytest")
    fi
fi

if (( WEB )); then
    echo "== Viewer"
    step "build wasm"          tools/build_web.sh
    step "web smoke"           uv run --no-sync --with playwright python tools/web_smoke.py --no-build
    grep -E '^  (ok  |FAIL)' "$log" | sed 's/^/      /'
fi

echo
if (( ${#failed[@]} )); then
    echo "GATE RED: ${failed[*]}"
    exit 1
fi
echo "GATE GREEN"
