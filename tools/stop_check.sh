#!/usr/bin/env bash
# Claude Code Stop hook (see .claude/settings.json and AGENTS.md).
# Runs only the cheap checks (cargo fmt, ruff) and only when Rust/Python sources are dirty.
# A failure blocks the turn from ending, at most once in a row. Tests stay in tools/check.sh.
set -uo pipefail
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/..}" || exit 0

# Already blocked once this stop; don't loop.
grep -q '"stop_hook_active": *true' <(cat) && exit 0

git status --porcelain -- '*.rs' '*.py' '*.pyi' 'Cargo.toml' 'pyproject.toml' | grep -q . || exit 0

# Common rustup locations (rustup default, Homebrew), in case cargo is not on PATH.
PATH="$PATH:$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin"
out=$(
    {
        cargo fmt --all --check >/dev/null 2>&1 || echo "cargo fmt --check failed (run: cargo fmt --all)"
        if [[ -x .venv/bin/ruff ]]; then
            .venv/bin/ruff check -q python tests tools 2>&1 | tail -n 15
            .venv/bin/ruff format -q --check python tests tools 2>&1 | tail -n 15
        fi
    }
)
[[ -z "$out" ]] && exit 0

cat >&2 <<EOF
Stop check failed on the working tree (fmt/lint only; see AGENTS.md "The gate"):
$out
Fix what's yours. If these files belong to another agent sharing this checkout, don't touch them; say so and stop.
EOF
exit 2
