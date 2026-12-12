"""MkDocs hooks for the docs site (mkdocs.yml `hooks:`).

The Markdown stays single-source: README.md and the files in docs/ are written for GitHub,
with links relative to where they sit in the repository. This hook makes the same files work
on the site:

* README.md becomes the site's home page (index.md), ACKNOWLEDGMENTS.md its acknowledgments
  page, and NOTICE and LICENSE are shown verbatim on pages of their own.
* A relative link to one of those files, or to a page under docs/, points at that page.
* A relative link to any other repository file (source code, tools, CITATION.cff) becomes an
  absolute GitHub link on the v3 branch, since the site doesn't carry the source.
* An image outside docs/ that a page shows (README's hero image) is copied into the site, and
  so is the viewer's icon (web/favicon.svg), as the site's logo.

A link to a path that doesn't exist is left alone, so `mkdocs build --strict` still fails on it.
"""

from __future__ import annotations

import html
import posixpath
import re
from pathlib import Path

from mkdocs.structure.files import File, Files

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/cameronhilton/simfire"
BRANCH = "v3"

# Repository files rendered as site pages: repo path -> (site page, how to render it).
PAGES = {
    "README.md": ("index.md", "markdown"),
    "ACKNOWLEDGMENTS.md": ("acknowledgments.md", "markdown"),
    "NOTICE": ("notice.md", "verbatim"),
    "LICENSE": ("license.md", "verbatim"),
}
VERBATIM_TITLES = {"NOTICE": "Notice", "LICENSE": "License"}
LOGO = "assets/simfire.svg"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}

MD_LINK = re.compile(r"(!?\[[^\]\n]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
HTML_ATTR = re.compile(r"""(\b(?:src|href)=")([^"]+)(")""")
FENCE = re.compile(r"^\s*(```|~~~)")

_repo_of_page: dict[str, str] = {}  # site page -> its repo path
_extra_images: set[str] = set()  # repo images outside docs/ the site carries


def _site_path(repo_path: str) -> str | None:
    """The site file (relative to docs/) that stands for a repo path, or None."""
    if repo_path in PAGES:
        return PAGES[repo_path][0]
    if repo_path.startswith("docs/"):
        return repo_path[len("docs/") :]
    if repo_path in _extra_images:
        return repo_path
    return None


def _split(target: str) -> tuple[str, str]:
    for sep in ("#", "?"):
        if sep in target:
            i = target.index(sep)
            return target[:i], target[i:]
    return target, ""


def _is_relative(target: str) -> bool:
    return not (re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith(("/", "#")))


def _resolve(page_repo_path: str, target: str) -> str | None:
    """Repo-relative path of a link target, or None if it isn't a relative file link."""
    if not _is_relative(target):
        return None
    path, _ = _split(target)
    if not path:
        return None
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(page_repo_path), path))
    return None if joined.startswith("..") else joined


def _rewrite(page_src: str, page_repo_path: str, target: str) -> str:
    repo_path = _resolve(page_repo_path, target)
    if repo_path is None or not (ROOT / repo_path).exists():
        return target  # not a repo file link, or broken: strict mode reports it
    _, suffix = _split(target)
    site = _site_path(repo_path)
    if site is not None:
        rel = posixpath.relpath(site, posixpath.dirname(page_src) or ".")
        return rel + suffix
    kind = "tree" if (ROOT / repo_path).is_dir() else "blob"
    return f"{GITHUB}/{kind}/{BRANCH}/{repo_path}{suffix}"


def _rewrite_markdown(markdown: str, page_src: str, page_repo_path: str) -> str:
    out, fenced = [], False
    for line in markdown.splitlines(keepends=True):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            line = MD_LINK.sub(
                lambda m: m[1] + _rewrite(page_src, page_repo_path, m[2]) + m[3], line
            )
            line = HTML_ATTR.sub(
                lambda m: m[1] + _rewrite(page_src, page_repo_path, html.unescape(m[2])) + m[3],
                line,
            )
        out.append(line)
    return "".join(out)


def _images_outside_docs(repo_path: str) -> set[str]:
    found = set()
    text = (ROOT / repo_path).read_text(encoding="utf-8")
    for m in [*MD_LINK.finditer(text), *HTML_ATTR.finditer(text)]:
        target = _resolve(repo_path, m[2])
        if (
            target
            and not target.startswith("docs/")
            and Path(target).suffix.lower() in IMAGE_EXT
            and (ROOT / target).is_file()
        ):
            found.add(target)
    return found


def on_files(files: Files, config) -> Files:
    for repo_path, (site, kind) in PAGES.items():
        _repo_of_page[site] = repo_path
        if kind == "markdown":
            files.append(File.generated(config, site, abs_src_path=str(ROOT / repo_path)))
            _extra_images.update(_images_outside_docs(repo_path))
        else:
            text = (ROOT / repo_path).read_text(encoding="utf-8")
            body = (
                f"# {VERBATIM_TITLES[repo_path]}\n\n"
                f"_The `{repo_path}` file from the [repository]({GITHUB}/blob/{BRANCH}/"
                f"{repo_path}), verbatim._\n\n```text\n{text}\n```\n"
            )
            files.append(File.generated(config, site, content=body))
    # The viewer's icon doubles as the site's logo and favicon (mkdocs.yml theme.logo).
    files.append(File.generated(config, LOGO, abs_src_path=str(ROOT / "web" / "favicon.svg")))
    for image in sorted(_extra_images):
        files.append(File.generated(config, image, abs_src_path=str(ROOT / image)))
    return files


def on_page_markdown(markdown: str, page, config, files) -> str:
    src = page.file.src_uri
    if src in _repo_of_page and PAGES[_repo_of_page[src]][1] == "verbatim":
        return markdown
    return _rewrite_markdown(markdown, src, _repo_of_page.get(src, f"docs/{src}"))
