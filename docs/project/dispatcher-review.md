# Dispatcher review

Refs #17 and #23. This review branch is based directly on public main. The original local commits are 51597fd and c1c6056. Only Dispatcher source, tests and this summary are included. The local integration versions also update engineering documentation; their original reports and raw execution artifacts remain in the source worktree.

## Verification

- The original two commits passed 28 Dispatcher tests.
- The isolated review branch adds compiler, bounded foreground polling and restricted evidence summaries. Run `python3 -B -m unittest discover -s tests -p 'test_dispatcher*.py'`.
- In a disposable repository with fixture-only Issue metadata and approvals, real Codex CLI 0.167.0 ran two exact-text documentation tasks sequentially in one bounded start. Both completed with exit code 0 and passed independent exact-text checks. GitHub and production grants were excluded from that probe. The original single GitHub Issue smoke test remains #23.
- Existing safety controls and robot source files are outside the changed paths. The tracked docs delta conflicts with local modifications in the main worktree's HANDOFF and must be reconciled separately if integrating that original delta.

## Operator entry points

- `python3 -m scripts.dispatcher.stage compile reviewed-spec.json --source-id 123` reads live Issue identity and accepted dependencies, validates the trusted specification and emits a versioned catalog. Review the content SHA-256 before using the existing batch grant command. Stage commands never create grants.
- `python3 -m scripts.dispatcher.stage start --grant <id> --manifest catalog.json --polls 12 --seconds 300` runs in the foreground and exits on limits, pause, failure or interruption. Set the dispatcher grant through the separate explicit operator step first. `stage status`, `stage pause`, `stage stop`, and `stage resume` reuse the existing worker shutdown and pause controls. Resume clears the marker; the operator restarts the foreground listener.
- `python3 -m scripts.dispatcher.stage summary <result.json>` emits numeric and fixed-form result fields for human review. The summary omits logs, commit diffs, paths, errors and attachments. GitHub publication remains a separate operator action.
- The portable review branch does not carry local robot and simulation files. Run simulation checks only on an approved local integration baseline with the expected assets and dependencies.

Issues #17 and #23 remain open for acceptance.
