"""Validate local engineering documentation without changing acceptance state."""
import re
from subprocess import CalledProcessError
from xml.etree import ElementTree
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

from scripts.docs.legacy_links import LOCAL_LOGS, bodex_url
from scripts.docs.graph import ROOT, SOURCE_ROOTS, committed_sources, fingerprint, git, graph_input, import_edges

MARKDOWN = MarkdownIt("commonmark").enable("table")
STATES = {"Backlog", "Todo", "In Progress", "Blocked", "Awaiting Acceptance", "Accepted"}
MODULE_STATES = {"已实现", "部分实现", "仅有接口", "待开发", "已废弃"}
FIELDS = {"id", "scope", "status", "depends", "modules", "criteria", "evidence", "commit", "blocker", "approval"}
MODULE_FIELDS = {"id", "name", "implementation", "source", "api", "io", "dependencies",
                 "callers", "tests", "acceptance", "evidence", "task", "issues"}
EMPTY = "—"


def markdown_links(body):
    for token in MARKDOWN.parse(body):
        for child in token.children or []:
            if child.type == "link_open":
                yield child.attrGet("href")
            elif child.type == "image":
                yield child.attrGet("src")


def table_records(path):
    headers = []
    records = []
    cells = []
    for token in MARKDOWN.parse(path.read_text(encoding="utf-8")):
        if token.type == "tr_open":
            cells = []
        elif token.type == "inline":
            cells.append(token.content.strip())
        elif token.type == "tr_close":
            if not headers:
                headers = cells
            else:
                records.append(dict(zip(headers, cells, strict=True)))
    return records


def local_files(cell, directory, root):
    for url in markdown_links(cell):
        parts = urlsplit(url)
        if parts.scheme or parts.netloc or not parts.path:
            continue
        target = (directory / unquote(parts.path)).resolve()
        if target.is_relative_to(root) and target.is_file():
            yield target


def has_evidence(record, directory, root):
    evidence_dir = root / "docs/evidence"
    return any(path.is_relative_to(evidence_dir)
               for path in local_files(record.get("evidence", ""), directory, root))


def task_errors(records, module_ids=None, root=ROOT):
    directory = root / "docs/project"
    errors = [] if records else ["任务清单为空"]
    ids = {row.get("id") for row in records}
    if len(ids) != len(records):
        errors.append("任务 ID 重复")
    for row in records:
        label = row.get("id", "?")
        if FIELDS - row.keys() or any(not row[field] for field in FIELDS & row.keys()):
            errors.append(f"{label}: 任务字段缺失或为空")
        if row.get("status") not in STATES:
            errors.append(f"{label}: 非法任务状态")
        if row.get("status") in {"Accepted", "Awaiting Acceptance"} and not has_evidence(row, directory, root):
            errors.append(f"{label}: 缺少实验或验证证据链接")
        if row.get("status") == "Accepted" and not any(
                path.suffix in {".md", ".log", ".txt"}
                for path in local_files(row.get("approval", ""), directory, root / "docs")):
            errors.append(f"{label}: 缺少用户或审查者正式确认链接")
        commit = row.get("commit", EMPTY)
        if commit != EMPTY and commit != "见 [交接](HANDOFF.md)":
            if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
                errors.append(f"{label}: commit 格式无效")
            else:
                try:
                    git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
                except CalledProcessError:
                    errors.append(f"{label}: commit 不存在 {commit}")
        if row.get("status") in {"Accepted", "Awaiting Acceptance"} and commit == EMPTY:
            errors.append(f"{label}: 缺少提交记录")
        if row.get("status") == "Blocked" and row.get("blocker") in (None, EMPTY):
            errors.append(f"{label}: 缺少阻塞原因")
        for field, valid in (("depends", ids - {label}), ("modules", module_ids)):
            refs = row.get(field, EMPTY)
            if refs != EMPTY and valid is not None and set(refs.split(", ")) - valid:
                errors.append(f"{label}: {field} 含未知引用")
    return errors


def module_errors(records, root, tasks):
    errors = [] if records else ["模块注册表为空"]
    if len({row.get("id") for row in records}) != len(records):
        errors.append("模块 ID 重复")
    for row in records:
        label = row.get("id", "?")
        if MODULE_FIELDS - row.keys() or any(not row[field] for field in MODULE_FIELDS & row.keys()):
            errors.append(f"{label}: 注册字段缺失或为空")
        if row.get("implementation") not in MODULE_STATES:
            errors.append(f"{label}: 非法实现状态")
        if row.get("implementation") in {"已实现", "仅有接口"} and row.get("source") in (None, EMPTY):
            errors.append(f"{label}: 实现或接口缺少源码路径")
        for field in ("source", "tests"):
            value = row.get(field, EMPTY)
            if value != EMPTY:
                for code_path in value.split(", "):
                    path = code_path.strip("`")
                    resolved = (root / path).resolve()
                    if not resolved.is_relative_to(root) or not resolved.is_file():
                        errors.append(f"{label}: {field} 文件不存在 {path}")
        if row.get("acceptance") not in STATES:
            errors.append(f"{label}: 非法模块验收状态")
        if row.get("acceptance") in {"Accepted", "Awaiting Acceptance"}:
            task = tasks.get(row.get("task"), {})
            if not has_evidence(row, root / "docs/architecture", root) or task.get("status") != row["acceptance"]:
                errors.append(f"{label}: 验收状态缺少对应任务和证据")
    return errors


def link_errors(path, root):
    errors = []
    for link in markdown_links(path.read_text(encoding="utf-8")):
        parts = urlsplit(link)
        if (parts.scheme or parts.netloc or not parts.path or bodex_url(path.name, link)
                or (path == root / "TEST_REPORT.md" and link in LOCAL_LOGS)):
            continue
        target = (path.parent / unquote(parts.path)).resolve()
        if not target.is_relative_to(root) or not target.exists():
            errors.append(f"{path.relative_to(root)}: 失效链接 {link}")
    return errors


def svg_topology(svg):
    namespace = {"s": "http://www.w3.org/2000/svg"}
    graph = ElementTree.fromstring(svg)
    nodes = {title.text for title in graph.findall(".//s:g[@class='node']/s:title", namespace)}
    edges = {tuple(title.text.split("->")) for title in graph.findall(".//s:g[@class='edge']/s:title", namespace)}
    return nodes, edges


def architecture_errors(root):
    errors = []
    docs = root / "docs/architecture"
    revision = None
    for name in ("current.md", "sequence-diagrams.md"):
        body = (docs / name).read_text(encoding="utf-8")
        for prefix in re.split(r"^\s*```mermaid\s*$", body, flags=re.M)[:-1]:
            marker = re.search(r"(?:Source commit: `([0-9a-f]{40})`|Diagram: Proposed)\s*$", prefix)
            if not marker:
                errors.append(f"{name}: Mermaid 缺少紧邻的源码 commit 或 Proposed 标记")
            elif marker.group(1):
                if revision and revision != marker.group(1):
                    errors.append(f"{name}: 实际图使用了不同的源码 commit")
                revision = marker.group(1)
    if not revision:
        return [*errors, "实际架构缺少源码 commit"]
    paths = (*SOURCE_ROOTS, "config", "docker-compose.yml", "docker", "scripts", ":(exclude)scripts/docs")
    if git("diff", "--name-only", revision, "HEAD", "--", *paths).strip():
        errors.append(f"架构图源码版本已过时: {revision}")
    dirty = git("status", "--porcelain", "--untracked-files=normal", "--", *paths).strip()
    if dirty:
        print("提醒：工作区有未提交的架构范围变更。图表按已提交源码检查。")
    sources = committed_sources(revision)
    edges = import_edges(sources)
    expected = fingerprint(graph_input(revision, sources, edges))
    svg = (docs / "dependency-graph.svg").read_text(encoding="utf-8")
    if f"<!-- ast-graph SHA256 {expected} -->" not in svg or revision not in svg:
        errors.append("dependency-graph.svg 源码版本或 AST 输入标识不一致")
    try:
        if svg_topology(svg) != (set(sources), edges):
            errors.append("dependency-graph.svg 节点或边与源码不符")
    except ElementTree.ParseError:
        errors.append("dependency-graph.svg XML 无法解析")
    return errors


def main():
    docs = ROOT / "docs"
    tasks = table_records(docs / "project/TASKS.md")
    modules = table_records(docs / "architecture/module-registry.md")
    errors = task_errors(tasks, {m["id"] for m in modules})
    errors.extend(module_errors(modules, ROOT, {t["id"]: t for t in tasks}))
    errors.extend(architecture_errors(ROOT))
    published = git("ls-files", "--", "*.md").splitlines()
    new_docs = [path for area in ("architecture", "project", "knowledge") for path in (docs / area).rglob("*.md")]
    pages = sorted(set([*(ROOT / path for path in published), *new_docs, docs / "index.md", docs / "en/index.md", ROOT / "AGENTS.md"]))
    for path in pages:
        if path.is_file():
            errors.extend(link_errors(path, ROOT))
    for error in errors:
        print(error)
    if errors:
        return 1
    print(f"Checked {len(tasks)} tasks, {len(modules)} modules, {len(pages)} Markdown files and architecture provenance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
