"""Generate a package-internal static import graph from committed Python files."""
import argparse
import ast
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOTS = ("dexdemo", "planning_service")
OUTPUT = ROOT / "docs/architecture/dependency-graph.svg"


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True)


def committed_sources(revision):
    sources = {}
    paths = git("ls-tree", "-r", "--name-only", revision, "--", *SOURCE_ROOTS)
    for path in paths.splitlines():
        file = Path(path)
        if file.suffix != ".py":
            continue
        parts = file.parent.parts if file.name == "__init__.py" else file.with_suffix("").parts
        sources[".".join(parts)] = (path, git("show", f"{revision}:{path}"))
    if not sources:
        raise ValueError(f"{revision}: no Python sources")
    return sources


def import_edges(sources):
    edges = set()
    for module, (path, source) in sources.items():
        package = module if Path(path).name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(ast.parse(source, filename=path)):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                targets = [
                    f"{base}.{alias.name}" if f"{base}.{alias.name}" in sources else base
                    for alias in node.names
                ]
            edges.update((module, target) for target in targets if target in sources and target != module)
    return edges


def graph_input(revision, sources, edges):
    def quote(value):
        return json.dumps(value, ensure_ascii=False)

    lines = [
        "digraph imports {",
        '  graph [rankdir=LR, bgcolor="white", pad=0.28, nodesep=0.17, ranksep=1.1, labelloc=t];',
        f'  label={quote(f"Python static imports · {revision} · {len(sources)} modules / {len(edges)} edges")};',
        '  node [shape=box, style="rounded,filled", fillcolor="#f2f6fa", color="#8096a9", fontname="Helvetica", fontsize=10];',
        '  edge [color="#7b8da0", arrowsize=0.6];',
    ]
    groups = {}
    for module in sorted(sources):
        parts = module.split(".")
        group = ".".join(parts[:2]) if parts[0] == "dexdemo" and any(
            name.startswith(".".join(parts[:2]) + ".") for name in sources
        ) else parts[0]
        groups.setdefault(group, []).append(module)
    for index, (group, modules) in enumerate(sorted(groups.items())):
        lines.append(f"  subgraph cluster_{index} {{ label={quote(group)}; color=\"#bdcbd8\";")
        lines.extend(f"    {quote(module)};" for module in modules)
        lines.append("  }")
    lines.extend(f"  {quote(src)} -> {quote(dst)};" for src, dst in sorted(edges))
    return "\n".join([*lines, "}", ""])


def fingerprint(dot):
    return hashlib.sha256(dot.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD", help="commit to analyze")
    args = parser.parse_args()
    revision = git("rev-parse", f"{args.rev}^{{commit}}").strip()
    sources = committed_sources(revision)
    edges = import_edges(sources)
    dot = graph_input(revision, sources, edges)
    svg = subprocess.check_output(["dot", "-Tsvg"], input=dot, text=True)
    OUTPUT.write_text(f"{svg.rstrip()}\n<!-- ast-graph SHA256 {fingerprint(dot)} -->\n", encoding="utf-8")
    print(f"{OUTPUT.relative_to(ROOT)}: {len(sources)} modules, {len(edges)} import edges")


if __name__ == "__main__":
    main()
