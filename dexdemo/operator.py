"""Human-only commands: acceptance levels, authorisation, calibration. Not reachable by the agent."""
from __future__ import annotations

import getpass
import sys

import yaml

from dexdemo.config import Config
from dexdemo.hand import POSES
from dexdemo.safety import LEVELS, Authorizer


def confirm(text: str) -> None:
    if not sys.stdin.isatty():
        sys.exit("This command needs a person at a terminal.")
    if input(f"{text}\nHand on the hardware e-stop? Type YES to continue: ") != "YES":
        sys.exit("Cancelled.")


def record_pose(config: Config, name: str, positions: dict[str, float]) -> None:
    path = config.dir / "poses.yaml"
    data = yaml.safe_load(path.read_text("utf-8"))
    data["poses"][name] = {j: round(float(positions[j]), 5) for j in config.hand_actions()}
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), "utf-8")


def main(config: Config, a) -> None:
    auth = Authorizer(config)
    who = a.operator or getpass.getuser()
    if a.action == "status":
        done = auth.accepted()
        for n, text in LEVELS.items():
            print(f"[{'x' if n in done else ' '}] {n:2} {text}")
        print("operator motion (level 5):", auth.refusal(5, "operator") or "authorised")
        print("agent motion (level 10):  ", auth.refusal(10, "agent") or "authorised")
    elif a.action == "accept":
        confirm(f"Record that level {a.level} ({LEVELS.get(a.level)}) PASSED on the real robot. Evidence: {a.note}")
        auth.accept(a.level, who, a.note)
    elif a.action == "authorize":
        confirm(f"Allow REAL motion up to level {a.level} ({LEVELS.get(a.level)}) for {a.minutes} minutes.")
        auth.authorize(a.level, who, a.minutes * 60)
    elif a.action == "revoke":
        auth.revoke()
    else:
        from dexdemo.control import Control
        control = Control(config, log_dir=a.log_dir)
        control.start(hold_tool=False)
        try:
            import time
            time.sleep(1.0)
            hand = control.hand
            if a.action == "read":
                state = hand.get_hand_state()
                print("connected:", state.connected, state.detail, "| e-stop ok:", state.estop_ok, "| tip:", state.tcp)
                for n, j in state.joints.items():
                    print(f"  {n}: {j.position:.5f}  effort {j.effort}")
                print("tool:", hand.get_tool_state())
            elif a.action == "record-pose":
                if a.name not in POSES:
                    sys.exit(f"poses: {POSES}")
                confirm(f"Store the CURRENT joint positions as {a.name}: {hand.get_joint_positions()}")
                record_pose(config, a.name, hand.get_joint_positions())
            elif a.action == "joint":
                q = hand.get_joint_positions()[a.name]
                confirm(f"Move {a.name} from {q:.4f} by {a.delta:+.4f} rad and back.")
                hand.move_to({a.name: q + a.delta}, "single_joint", 5, "operator")
                hand.move_to({a.name: q}, "single_joint", 5, "operator")
            elif a.action == "hold":
                confirm("Present the tweezers; the fingers will close around them.")
                print("held:", hand.hold_tool())
            elif a.action == "cycle":
                confirm(f"Open and close the tweezers {a.count} times.")
                hand.maintain_tool_grasp()
                for i in range(a.count):
                    hand.close_tweezer()
                    hand.release_pressure()
                    print(i + 1, hand.get_tool_state())
            elif a.action == "skill":
                args = dict(p.split("=", 1) for p in a.args)
                confirm(f"Run {a.name} {args} as operator.")
                print(control.skills.run(a.name, args, source="operator"))
            elif a.action == "pick":
                confirm(f"Approach and align over '{a.name}' without grasping (level 8)." if a.align_only else f"One full supervised pick of '{a.name}' (level 9).")
                for s, args in (("locate_target", {"label": a.name}), *((n, {}) for n in ("prepare_tweezer", "approach_target", "fine_align", "grasp_target", "lift_target", "verify_grasp"))):
                    r = control.skills.run(s, args, source="operator")
                    print(s, r["status"], r["reason"] or "")
                    if not r["ok"] or (a.align_only and s == "fine_align"):
                        break
        finally:
            control.close()
