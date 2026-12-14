#!/usr/bin/env bash
# Build the GitHub Pages site into _site/, the same way .github/workflows/pages.yml does:
#   _site/          the browser viewer (web/, with a fresh simfire.wasm)
#   _site/docs/     the docs (mkdocs.yml, built --strict: a broken link fails the build)
# Test it locally (the viewer at /, the docs at /docs/):
#   python3 -m http.server -d _site 8800
# or under the /simfire/ subpath GitHub Pages uses, in headless Chromium, docs links included:
#   uv run --no-sync --with playwright python tools/web_smoke.py --site _site
# Options: --no-wasm (reuse web/simfire.wasm).
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_WASM=1
for arg in "$@"; do
    case "$arg" in
        --no-wasm) BUILD_WASM=0 ;;
        *) echo "usage: tools/build_site.sh [--no-wasm]" >&2; exit 2 ;;
    esac
done

if [[ $BUILD_WASM == 1 ]]; then
    tools/build_web.sh
fi
[[ -f web/simfire.wasm ]] || { echo "web/simfire.wasm is missing: run tools/build_web.sh" >&2; exit 1; }

# The docs. --only-group installs just the docs tools (not the Rust extension); NO_MKDOCS_2_WARNING
# silences Material's end-of-life banner, which isn't a build warning.
NO_MKDOCS_2_WARNING=1 uv run --locked --only-group docs mkdocs build --strict --clean --site-dir site

rm -rf _site
mkdir -p _site
# The viewer: web/'s tracked files only (never local exports in web/scenarios/), plus the wasm.
git ls-files -z web | while IFS= read -r -d '' f; do
    mkdir -p "_site/$(dirname "${f#web/}")"
    cp "$f" "_site/${f#web/}"
done
cp web/simfire.wasm _site/simfire.wasm
# An empty local-scenario list, so the viewer's lookup of it doesn't 404 on the site.
mkdir -p _site/scenarios
echo "[]" > _site/scenarios/index.json
cp -R site _site/docs
# Pages serves the site root's 404.html for any missing path; mkdocs's uses absolute links
# (site_url), so it works from there.
cp site/404.html _site/404.html

for f in index.html simfire.wasm gallery/index.json docs/index.html 404.html; do
    [[ -s "_site/$f" ]] || { echo "_site/$f is missing" >&2; exit 1; }
done
echo "_site: $(find _site -type f | wc -l | tr -d ' ') files, $(du -sh _site | cut -f1)"
