"""Translate GitHub metadata into dispatch eligibility."""
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

REPO = "kkbo99/skill"
READY = {"ready", "sync: ready", "status: ready"}


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    body: str
    author: str
    state: str
    labels: tuple[str, ...]
    terminal: bool = False
    author_id: int | None = None
    author_association: str = ""
    node_id: str = ""

    @classmethod
    def from_api(cls, data):
        return cls(data["number"], data["title"], data.get("body") or "",
                   data["user"]["login"], data["state"],
                   tuple(sorted({label["name"].casefold() for label in data["labels"]})),
                   data.get("locked", False), data["user"].get("id"),
                   data.get("author_association", ""), data.get("node_id", ""))

    @property
    def digest(self):
        content = [REPO, self.number, self.title, self.body, self.author]
        return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()

    @property
    def statuses(self):
        return set(self.labels).intersection({
            "status: todo", "status: ready", "status: backlog", "status: in progress",
            "status: blocked", "status: awaiting acceptance", "status: accepted",
        })

    @property
    def ready(self):
        return bool(set(self.labels) & READY)

    @property
    def declared_dependencies(self):
        result = set()
        for line in self.body.splitlines():
            match = re.fullmatch(r"\s*(?:Depends on|Blocked by|前置依赖):\s*(.*?)\s*", line, re.I)
            if not match:
                continue
            refs = match[1]
            if refs.casefold() in {"", "none", "—", "无"}:
                continue
            if not re.fullmatch(r"#\d+(?:\s*,\s*#\d+)*", refs):
                raise ValueError("unsupported dependency line; use GitHub dependencies or #N, #M")
            result.update(int(ref) for ref in re.findall(r"#(\d+)", refs))
        return result


def sort_key(issue):
    labels = " ".join(issue.labels)
    match = re.search(r"\bpriority:\s*p([0-9])\b", labels)
    if not match:
        match = re.search(r"\[P([0-9])\]", issue.title)
    return (int(match[1]) if match else 9, issue.number)


def reasons(issue, approval, dependencies, prior, *, paused=False):
    result = []
    if paused or issue.terminal or set(issue.labels) & {"pause", "paused", "dispatch: paused", "dispatch:paused"}:
        result.append("paused")
    if issue.state != "open":
        result.append("issue closed")
    if issue.statuses - {"status: todo", "status: ready"} or len(issue.statuses) > 1:
        result.append("issue status is not dispatchable")
    if not approval:
        result.append("not approved")
    elif approval["digest"] != issue.digest:
        result.append("approved version changed")
    for dep in dependencies:
        if dep.state != "closed" or dep.statuses != {"status: accepted"}:
            result.append(f"dependency #{dep.number} not accepted")
    if prior and (prior["status"] == "Running" or prior["approval_id"] == (approval or {}).get("id")):
        result.append(f"already claimed ({prior['status']})")
    return result


def safe_path(value):
    path = PurePosixPath(value)
    if path.as_posix() == value and all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and not part.startswith(".")
                                      for part in path.parts):
        if (path.parts[0:1] == ("docs",) and path.parts[1:2] != ("evidence",)
                and path.suffix == ".md" and path.name.casefold() not in {"agents.md", "skill.md"}):
            return value
        if path.parts[0:1] == ("tests",) and path.name.startswith("test_") and path.suffix == ".py":
            return value
    raise ValueError(f"path outside first-release scope: {value}")
