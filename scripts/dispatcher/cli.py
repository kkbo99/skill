"""Read GitHub tasks and explicitly dispatch at most one approved task."""
import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import uuid
from pathlib import Path

from scripts.dispatcher import worker
from scripts.dispatcher.policy import REPO, Issue, reasons, safe_path, sort_key


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


class Github:
    def api(self, endpoint, paginated=False):
        args = ["gh", "api", "--hostname", "github.com"]
        if paginated:
            args += ["--paginate", "--slurp"]
        response = subprocess.run([*args, f"repos/{REPO}/{endpoint}"], timeout=worker.limit(30), check=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        result = json.loads(response.stdout)
        return [item for page in result for item in page] if paginated else result

    def issues(self):
        return [Issue.from_api(row) for row in self.api("issues?state=open&per_page=100", True)
                if "pull_request" not in row]

    def issue(self, number):
        row = self.api(f"issues/{number}")
        if "pull_request" in row:
            raise ValueError(f"#{number} is a pull request")
        return Issue.from_api(row)

    def dependencies(self, issue):
        rows = self.api(f"issues/{issue.number}/dependencies/blocked_by?per_page=100", True)
        native = set()
        for row in rows:
            if row.get("repository_url") != f"https://api.github.com/repos/{REPO}":
                raise ValueError("cross-repository dependency requires manual handling")
            native.add(row["number"])
        return [self.issue(number) for number in sorted(native | issue.declared_dependencies)]


class Dispatcher:
    def __init__(self, root, github=None):
        top = worker.git(root, "rev-parse", "--show-toplevel").stdout.rstrip(b"\n")
        self.root = Path(os.fsdecode(top)).resolve()
        origin = worker.git(self.root, "config", "--get", "remote.origin.url").stdout.decode().strip()
        if not re.fullmatch(r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)kkbo99/skill(?:\.git)?", origin):
            raise ValueError("Git origin must identify github.com/kkbo99/skill")
        self.github = github if github is not None else Github()
        common = worker.git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout
        self.state = Path(os.fsdecode(common.rstrip())) / "dispatcher"
        self.approval_file = self.state / "allowlist.json"
        self.run_file = self.state / "claims.json"
        self.pause_file = self.state / "paused"
        self.lock_file = self.state / "worker.lock"

    def approvals(self):
        return worker.read_json(self.approval_file, {})

    def claims(self):
        return worker.read_json(self.run_file, {})

    def get_baseline(self):
        return worker.git(self.root, "rev-parse", "HEAD").stdout.decode().strip()

    def init_state(self):
        self.state.mkdir(mode=0o700, exist_ok=True)

    def summary(self, issue, approval, prior):
        deps = self.github.dependencies(issue)
        why = reasons(issue, approval, deps, prior, paused=self.pause_file.exists())
        if approval and approval["baseline"] != self.get_baseline():
            why.append("approved Git baseline changed")
        if approval and "dependencies" in approval and approval["dependencies"] != [dep.number for dep in deps]:
            why.append("approved dependency set changed")
        return {
            "issue": issue.number, "title": issue.title, "url": f"https://github.com/{REPO}/issues/{issue.number}",
            "state": issue.state, "labels": issue.labels, "content_sha256": issue.digest,
            "issue_node_id": issue.node_id, "author_id": issue.author_id,
            "author_association": issue.author_association,
            "sync_ready": issue.ready, "approved": bool(approval and approval["digest"] == issue.digest),
            "dependencies": [{"issue": dep.number, "state": dep.state, "labels": dep.labels} for dep in deps],
            "eligible": not why, "reasons": why,
        }

    def plan(self, number):
        if number:
            issue = self.github.issue(number)
            key = str(number)
            return self.summary(issue, self.approvals().get(key), self.claims().get(key))
        return [self.plan(int(key)) for key in self.sorted_approved(self.approvals())]

    def sorted_approved(self, approvals):
        issues = [self.github.issue(int(key)) for key in approvals]
        return [str(issue.number) for issue in sorted(issues, key=sort_key)]

    def approve(self, args):
        self.init_state()
        with worker.lock(self.lock_file):
            issue = self.github.issue(args.issue)
            if issue.digest != args.version:
                raise ValueError("approve requires the exact currently reviewed content SHA-256")
            paths = sorted({safe_path(path) for path in args.path})
            if any(path.startswith("tests/") for path in paths) and not args.test:
                raise ValueError("test-file tasks require a foreground, predetermined test command")
            if args.expect_text is None and not args.test:
                raise ValueError("approve a predetermined --test or exact --expect-text")
            if args.expect_text is not None and len(paths) != 1:
                raise ValueError("--expect-text requires exactly one path")
            if not args.instruction.strip():
                raise ValueError("a human-approved instruction is required")
            approvals = self.approvals()
            key = str(issue.number)
            prior = self.claims().get(key)
            if prior and prior["status"] != "Blocked":
                raise ValueError("only a Blocked claim can be reapproved")
            if bool(prior) != args.retry:
                raise ValueError("a Blocked claim requires explicit --retry; fresh tasks omit it")
            approval = {
                "id": uuid.uuid4().hex, "number": issue.number, "digest": issue.digest,
                "baseline": self.get_baseline(), "approved_at": worker.utc(),
                "instruction": args.instruction, "paths": paths,
                "test": shlex.split(args.test) if args.test else [],
                "expected": args.expect_text,
            }
            if args.test and not approval["test"]:
                raise ValueError("test command is empty")
            if approval["test"] and Path(approval["test"][0]).name in {"sh", "bash", "zsh", "sudo", "docker", "ssh",
                                                             "gh", "codex", "git", "env"}:
                raise ValueError("approve a direct local test runner command")
            eligibility = self.summary(issue, approval, None)
            approval["dependencies"] = [dep["issue"] for dep in eligibility["dependencies"]]
            approvals[key] = approval
            worker.write_json(self.approval_file, approvals)
            return {"issue": issue.number, "version": issue.digest, "eligible": eligibility["eligible"],
                    "reasons": eligibility["reasons"], "approval_id": approval["id"]}

    def stop(self):
        self.init_state()
        self.pause_file.touch(mode=0o600, exist_ok=True)
        return {"paused": True}

    def resume(self):
        self.init_state()
        with worker.lock(self.lock_file):
            self.pause_file.unlink(missing_ok=True)
        return {"paused": False}

    def recover(self, claims):
        for record in claims.values():
            if record["status"] == "Running":
                record.update(status="Blocked", reason="interrupted worker; inspect retained worktree",
                              finished=worker.utc())
                worker.handoff(record, Path(record["directory"]))
                worker.write_json(self.run_file, claims)

    def run_once(self, number, timeout, auth_home):
        self.init_state()
        with worker.lock(self.lock_file) as descriptor:
            approvals, claims = self.approvals(), self.claims()
            self.recover(claims)
            candidates = [str(number)] if number else self.sorted_approved(approvals)
            for key in candidates:
                issue = self.github.issue(int(key))
                approval, prior = approvals.get(key), claims.get(key)
                plan = self.summary(issue, approval, prior)
                if plan["eligible"]:
                    return self.execute(issue, approval, claims, timeout, auth_home, descriptor)
                if number:
                    raise ValueError("; ".join(plan["reasons"]))
            raise ValueError("no eligible approved issue")

    def execute(self, issue, approval, claims, timeout, auth_home, descriptor, recheck=None):
        with worker.window(timeout):
            return self._execute(issue, approval, claims, timeout, auth_home, descriptor, recheck)

    def _execute(self, issue, approval, claims, timeout, auth_home, descriptor, recheck):
        run_id = uuid.uuid4().hex[:12]
        branch = f"dispatch/issue-{issue.number}-{run_id}"
        attempt = self.state / f"issue-{issue.number}-{run_id}"
        attempt.mkdir(mode=0o700)
        # The worker tree is separate from the git database and private evidence.
        worktrees = self.root.parent / f".{self.root.name}-dispatch-worktrees"
        worktrees.mkdir(mode=0o700, exist_ok=True)
        tree = (worktrees / f"{issue.number}-{run_id}").resolve()
        baseline = approval["baseline"]
        record = {
            "number": issue.number, "status": "Running", "approval_id": approval["id"],
            "digest": issue.digest, "baseline": baseline, "branch": branch,
            "started": worker.utc(), "directory": str(attempt), "worktree": str(tree),
            "timeout_seconds": timeout, "grant_id": approval.get("grant_id"),
            "catalog_sha256": approval.get("catalog_sha256"),
        }
        key = str(issue.number)
        claims[key] = record
        worker.write_json(self.run_file, claims)
        worker.write_json(attempt / "approval.json", approval)
        worker.write_json(attempt / "result.json", record)
        halted = False

        def handle_stop(_signum, _frame):
            nonlocal halted
            halted = True

        def stopped():
            return halted or self.pause_file.exists()

        writable = approval["paths"] if approval.get("tier") else None
        read_only = approval.get("tier") == "read"
        fixtures = approval.get("fixtures", {})
        fixture_reads = [Path(path) for path in fixtures.values()]
        verification_reads = fixture_reads + [Path(path) for path in approval.get("runtime_roots", [])]
        previous = {sig: signal.signal(sig, handle_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            worker.git(self.root, "worktree", "add", "-b", branch, str(tree), baseline)
            if any(os.path.lexists(tree / name) for name in (".codex", ".agents", ".mcp.json")):
                raise ValueError("checkout contains project-level Codex configuration; review manually")
            for name, path in fixtures.items():
                link = tree / name
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(path, target_is_directory=True)
            if writable is not None and any(not (tree / name).parent.is_dir() for name in writable):
                raise ValueError("approved paths must use existing project directories")
            codex, env = worker.codex_environment(auth_home, attempt)
            protected = (self.root, self.state.parent, attempt, auth_home)
            if any(tree.is_relative_to(path) or path == Path("/") for path in protected):
                raise ValueError("worktree must be disjoint from credential and state directories")
            self.check_sandbox(codex, tree, env, attempt, protected, stopped, descriptor,
                               writable=writable, timeout=worker.limit(30))
            current = self.github.issue(issue.number)
            if recheck:
                recheck(current)
            refreshed = self.summary(current, approval, None)
            if refreshed["reasons"]:
                raise ValueError("eligibility changed before Codex launch")
            if stopped():
                raise ValueError("stopped before Codex launch")
            result = worker.process(worker.codex_command(codex, tree, protected, writable, fixture_reads), tree,
                                    attempt / "codex.jsonl", env, worker.limit(timeout), stopped, prompt=worker.prompt(approval), lock_fd=descriptor)
            record["codex_exit"] = result.exit_code
            if result.interruption or result.exit_code:
                raise ValueError(result.interruption or "Codex CLI failed")
            if not worker.completed(attempt / "codex.jsonl"):
                raise ValueError("Codex did not produce a completed turn")
            changed, check, patch = worker.capture(
                tree, baseline, branch, approval["paths"], attempt, read_only=read_only, fixtures=fixtures)
            if read_only:
                worker.report(attempt / "codex.jsonl", attempt / "report.md")
            record.update(changed=changed, diff_check_exit=check)
            if check:
                raise ValueError("git diff --check failed")
            worker.verify_result(tree, approval, changed)
            if approval["expected"] is not None:
                record["content_check"] = "passed"
            if approval["test"]:
                result = worker.process([*worker.sandbox_prefix(codex, tree, protected, (), verification_reads), *approval["test"]],
                                        tree, attempt / "test.log", worker.sandbox_env(env), worker.limit(timeout), stopped,
                                        lock_fd=descriptor)
                record["test_exit"] = result.exit_code
                _, after_check, after_patch = worker.capture(
                    tree, baseline, branch, approval["paths"], attempt, prefix="post-test-", fixtures=fixtures)
                if result.interruption or result.exit_code:
                    raise ValueError(result.interruption or "approved tests failed")
                worker.require_executed_tests(attempt / "test.log", approval.get("tier"))
                if after_check or patch != after_patch:
                    raise ValueError("approved tests changed the reviewed patch")
            current = self.github.issue(issue.number)
            if recheck:
                recheck(current)
            reviewed = self.summary(current, approval, None)
            worker.limit(timeout)
            if stopped() or reviewed["reasons"]:
                raise ValueError("stopped or eligibility changed during execution")
            record.update(status="Awaiting Acceptance", reason="approved local verification passed")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            # Git/CLI stderr and prompts remain private, outside public handoff fields.
            reason = (f"{type(exc).__name__}: {exc}" if isinstance(exc, (RuntimeError, ValueError, TimeoutError))
                      else type(exc).__name__)
            record.update(status="Blocked", reason=reason)
            if not (attempt / "changes.diff").exists() and tree.is_dir():
                try:
                    worker.capture(tree, baseline, branch, approval["paths"], attempt, fixtures=fixtures)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            record["finished"] = worker.utc()
            worker.handoff(record, attempt)
            worker.write_json(self.run_file, claims)
        return record

    def check_sandbox(self, codex, tree, env, attempt, protected, stopped, descriptor, *,
                      writable=None, timeout=30):
        marker = attempt / "outside-marker"
        marker.write_text("sandbox boundary fixture\n", encoding="utf-8")
        name = ".disp-sandbox-probe"
        scope = None if writable is None else ([name] if writable else [])
        if writable == []:
            write_probe = 'if (echo forbidden > .disp-sandbox-probe) 2>/dev/null; then exit 83; fi; '
        else:
            write_probe = ('(set -C; printf "workspace write verified\\n" > .disp-sandbox-probe); '
                           'rm .disp-sandbox-probe; ')
        probe = (
            'set -eu; marker="$1"; '
            'if cat "$marker" >/dev/null 2>&1; then exit 81; fi; '
            'if (echo forbidden > "$marker") 2>/dev/null; then exit 82; fi; '
            + write_probe + 'echo "requested workspace mode verified; outside read/write denied"'
        )
        try:
            result = worker.process([*worker.sandbox_prefix(codex, tree, protected, scope), "/bin/sh", "-c",
                                     probe, "probe", str(marker)], tree, attempt / "sandbox.log",
                                    worker.sandbox_env(env), timeout, stopped, lock_fd=descriptor)
            if result.interruption or result.exit_code:
                raise ValueError(f"sandbox probe failed ({result.interruption or result.exit_code})")
        finally:
            marker.unlink(missing_ok=True)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    parser.set_defaults(command="list")
    for name in ("list", "status", "stop", "resume", "allowlist"):
        commands.add_parser(name)
    plan = commands.add_parser("plan")
    plan.add_argument("issue", type=positive, nargs="?")
    approve = commands.add_parser("approve")
    approve.add_argument("issue", type=positive)
    approve.add_argument("--version", required=True)
    approve.add_argument("--instruction", required=True)
    approve.add_argument("--path", action="append", required=True)
    approve.add_argument("--test", help="trusted foreground test command, split as argv, no shell")
    approve.add_argument("--expect-text")
    approve.add_argument("--retry", action="store_true")
    run = commands.add_parser("run-once")
    run.add_argument("issue", nargs="?", type=positive)
    run.add_argument("--timeout", default=900, type=positive, help="maximum seconds per execution/test phase")
    run.add_argument("--codex-home", type=Path, default=Path.home() / ".codex")
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        dispatcher = Dispatcher(Path.cwd())
        match args.command:
            case "list":
                show([{"issue": issue.number, "title": issue.title, "labels": issue.labels,
                       "sync_ready": issue.ready, "content_sha256": issue.digest}
                      for issue in sorted(dispatcher.github.issues(), key=sort_key)])
            case "plan":
                show(dispatcher.plan(args.issue))
            case "allowlist":
                show(dispatcher.approvals())
            case "status":
                show({"paused": dispatcher.pause_file.exists(), "claims": dispatcher.claims()})
            case "approve":
                show(dispatcher.approve(args))
            case "stop":
                show(dispatcher.stop())
            case "resume":
                show(dispatcher.resume())
            case "run-once":
                if args.timeout > 3600:
                    raise ValueError("timeout must not exceed 3600 seconds")
                record = dispatcher.run_once(args.issue, args.timeout, args.codex_home.resolve())
                show(record)
                return int(record["status"] != "Awaiting Acceptance")
    except subprocess.CalledProcessError as exc:
        print(f"dispatcher: external command failed (exit {exc.returncode}); check CLI login and access",
              file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"dispatcher: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
