"""Render explicit links outside docs/ using local repository files."""
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

from mkdocs.structure.files import File

from scripts.docs.legacy_links import LEGACY_LINE_ANCHOR, LOCAL_LOGS, bodex_url

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LINK = re.compile(r"(\]\()((?:\.\./|evidence/)[^<>\s)]+)(\))")
SOURCE_TYPES = {".py": "python", ".sh": "bash", ".yaml": "yaml", ".yml": "yaml", ".json": "json", ".txt": "text", ".sha256": "text"}
source_urls = {}
evidence_urls = {}


def repository_target(page, link):
    parsed = urlsplit(link)
    path = (page.parent / unquote(parsed.path)).resolve()
    if path.is_relative_to(ROOT) and not path.is_relative_to(DOCS):
        return path
    return None


def on_files(files, *, config):
    source_urls.clear()
    evidence_urls.clear()
    tracked = subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z"], text=True).split("\0")
    allowed = {ROOT / path for path in tracked if path and not path.startswith(".")}
    allowed.add(ROOT / "AGENTS.md")
    for page in list(files.documentation_pages()):
        origin = DOCS / page.src_uri
        for match in LINK.finditer(page.content_string):
            link = match.group(2)
            parsed = urlsplit(link)
            local = (origin.parent / unquote(parsed.path)).resolve()
            evidence = DOCS / "evidence"
            if local.is_relative_to(evidence) and local.is_dir() and local not in evidence_urls:
                uri = local.relative_to(DOCS).as_posix() + "/index.md"
                if files.get_file_from_path(uri) is None:
                    entries = [item for item in sorted(local.iterdir()) if item in allowed and item.is_file()]
                    body = f"# {local.relative_to(DOCS).as_posix()}\n\n"
                    body += "\n".join(f"- [{item.name}]({item.name})" for item in entries)
                    files.append(File.generated(config, uri, content=body))
                evidence_urls[local] = uri
            path = repository_target(origin, link)
            if path not in allowed or not path.is_file() or path in source_urls:
                continue
            repo_path = path.relative_to(ROOT).as_posix()
            raw = path.read_text(encoding="utf-8")
            if path.suffix == ".md":
                uri = f"repository/{repo_path}"
                body = raw
            elif path.suffix in SOURCE_TYPES:
                uri = f"repository/{repo_path}.md"
                language = SOURCE_TYPES[path.suffix]
                body = f"# {repo_path}\n\n````{language}\n{raw.rstrip()}\n````\n"
            else:
                continue
            source_urls[path] = uri
            files.append(File.generated(config, uri, content=body))
    return files


def on_page_markdown(markdown, *, page, config, files):
    origin = DOCS / page.file.src_uri
    if page.file.src_uri.startswith("repository/") and page.file.src_uri.endswith(".md"):
        origin = ROOT / page.file.src_uri.removeprefix("repository/")

    def rewrite(match):
        link = match.group(2)
        upstream = bodex_url(origin.name, link)
        if upstream:
            return f"]({upstream})"
        target = repository_target(origin, link)
        local = (origin.parent / unquote(urlsplit(link).path)).resolve()
        uri = source_urls.get(target) or evidence_urls.get(local)
        if not uri and origin.is_relative_to(ROOT) and not origin.is_relative_to(DOCS):
            target = (origin.parent / unquote(urlsplit(link).path)).resolve()
            if target.is_relative_to(DOCS):
                uri = target.relative_to(DOCS).as_posix()
        if not uri:
            return match.group(0)
        rel = os.path.relpath(uri, Path(page.file.src_uri).parent)
        fragment = urlsplit(link).fragment
        return f"]({rel}{'#' + fragment if fragment else ''})"

    if origin.name == "P4_ACCEPTANCE_f94152a.md":
        markdown = markdown.replace(LEGACY_LINE_ANCHOR, LEGACY_LINE_ANCHOR.split("#")[0] + "#12-分阶段开发与验收门按依赖执行")
    if origin == ROOT / "TEST_REPORT.md":
        for path in sorted(LOCAL_LOGS):
            markdown = re.sub(r"\[([^\]]+)\]\(" + re.escape(path) + r"\)", rf"\1（本地归档 `{path}`）", markdown)

    # Rebase links from root archive Markdown. Local source pages contain literal source code.
    if origin.parent == ROOT and origin.suffix == ".md":
        def from_root(match):
            link = match.group(2)
            return rewrite(match) if ".." in link else rebase_root_link(match, page)
        return re.sub(r"(\]\()((?:docs/|\.\./)[^<>\s)]+)(\))", from_root, markdown)
    return LINK.sub(rewrite, markdown)


def rebase_root_link(match, page):
    parsed = urlsplit(match.group(2))
    uri = parsed.path.removeprefix("docs/")
    rel = os.path.relpath(uri, Path(page.file.src_uri).parent)
    return f"]({rel}{'#' + parsed.fragment if parsed.fragment else ''})"



def on_post_page(output, *, page, config):
    if page.file.src_uri.startswith("en/"):
        return output.replace('<html lang="zh"', '<html lang="en"', 1)
    return output
