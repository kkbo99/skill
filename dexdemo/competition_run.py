"""Run registered competition missions through OpenRUA and a local simulation Control."""
import argparse
import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from dexdemo.agent.runner import run_task


@dataclass(frozen=True)
class Mission:
    profile: str
    prompt: str
    verifier: str
    goal: tuple = ()


LIFE = ("整理餐后桌面。先用 ObserveScene 查看场景，再开桶盖投放垃圾，归置餐具，最后用 cloth 擦桌并挂好。"
        "抓取或放置前用 CheckReach 判断能否够到，结果为 move 时用 MoveBase 移动底座。"
        "同一目标失败两次后用 SkipItem 跳过，继续其余任务。结束时调用 VerifyMission，如实报告未完成项。")

MISSIONS = {
    "life-mock": Mission("life-mock", LIFE, "VerifyMission"),
    "life-c1": Mission("life-c1", LIFE, "VerifyMission"),
    "box-transfer": Mission("box", "在当前双台场景检索方块抓取先验，规划并执行整机搬放，独立复核释放。", "verify_box_transfer"),
    "carton-wrist": Mission("wrist", "在限定腕台验证牛奶盒名义和扰动抓放，并复核张手负对照。", "verify_carton_wrist"),
    "dry-lid": Mission("c1", "在当前仿真打开干垃圾桶盖，验证是否已稳定完全开启。", "OpenLid", (("receiver", "dry_waste_bin"),)),
    "wet-lid": Mission("c1", "在当前仿真打开湿垃圾桶盖，验证是否已稳定完全开启。", "OpenLid", (("receiver", "wet_waste_bin"),)),
    "carton-pick": Mission("c1", "从当前桌面抓起 milk_carton_1，验证实际持物。", "PickObject", (("instance", "milk_carton_1"),)),
    "carton-place": Mission("c1", "将当前持有的 milk_carton_1 放进 dry_waste_bin，验证释放。", "PlaceObject", (("instance", "milk_carton_1"), ("receiver", "dry_waste_bin"))),
    "spoon-observation": Mission("c1", "用已绑定的双视角观测评估勺面是否具备当前规划所需的几何条件。", "observe_competition_target"),
    "wipe": Mission("c1", "在当前物理状态下用抹布清洁桌面并核验结果。", "WipeSurface"),
}


def scripted_decider(missions):
    """Deterministic Responses fixture. Identifiers come from actual Control replies."""
    def choose(items):
        users = [i for i, item in enumerate(items) if item.get("role") == "user"]
        mission = missions[len(users) - 1]
        results = [json.loads(item["output"]) for item in items[users[-1] + 1:]
                   if item.get("type") == "function_call_output"]
        if mission.startswith("life-"):
            from dexdemo.life import next_action
            scene = results[-1].get("data", {}).get("scene") if results else None
            if scene:
                step = next_action(scene)
            else:
                step = None if results else ("ObserveScene", {})
            return (*step, "") if step else (None, {}, "Consult the current Control verdict.")
        if results and not results[-1]["ok"]:
            return None, {}, "Control rejected the operation: " + str(results[-1].get("reason"))
        if mission == "box-transfer":
            if not results:
                return "retrieve_grasps", {
                    "object_id": "box", "scene_revision": "wa37_dual_pedestal/(0.3, -0.3, 0.0)",
                    "action": "pick_place", "validation_scope": "seven_axis_simulation",
                    "min_level": "generated", "physical_profile": "phy01_mu08_table10_4nm",
                    "allow_prior": True, "top_k": 24}, ""
            if len(results) == 1:
                candidates = results[-1]["data"]["candidates"]
                if not candidates:
                    return None, {}, "No candidate available"
                # Layout A's registered benchmark prior, when present in the verified library.
                chosen = next((row for row in candidates if row["grasp_id"].endswith("/21")), candidates[0])
                return "plan_box_transfer", {"grasp_id": chosen["grasp_id"]}, ""
            if len(results) == 2:
                return "execute_box_transfer", {"plan_id": results[-1]["data"]["plan_id"]}, ""
            if len(results) == 3:
                return "verify_box_transfer", {"execution_id": results[-1]["data"]["execution_id"]}, ""
        elif not results:
            args = {"dry-lid": {"receiver": "dry_waste_bin"}, "wet-lid": {"receiver": "wet_waste_bin"},
                    "carton-pick": {"instance": "milk_carton_1", "grasp_id": "o6_task_settled/6bc379728ec7aff70bd34608"},
                    "carton-place": {"instance": "milk_carton_1", "receiver": "dry_waste_bin"}, "wipe": {}, "spoon-observation": {}, "carton-wrist": {}}
            return MISSIONS[mission].verifier, args[mission], ""
        return None, {}, "Consult the current Control verdict."
    return choose


LEVELS = {"flow_only_no_physics": "流程模拟，无物理", "simulation_physics": "物理仿真"}
STATUS = {"done": "完成", "not_done": "未完成", "unknown": "无法判断"}


def report(control, turn):
    """Save the verdict of one task goal by goal and show it."""
    if "goals" not in turn:
        print("没有可用的裁决，仿真已停止")
        return
    (control.output / "mission.json").write_text(
        json.dumps(turn, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{LEVELS[turn['evidence_level']]}] 完成 {turn['progress']}")
    for name, row in turn["goals"].items():
        failed = row.get("last_failure")
        notes = [row.get("observed"), failed and " ".join(
            filter(None, (failed["skill"], failed["phase"], failed["reason"])))]
        print(f"  {name}: {STATUS[row['status']]}" + "".join(f"，{note}" for note in notes if note))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("missions", choices=sorted(MISSIONS), nargs="+")
    parser.add_argument("--driver", choices=("scripted", "astra"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fail", action="append", default=[], metavar="SKILL:TARGET:COUNT[:uncertain]",
                        help="life-mock only: make a skill fail on a target, repeatable")
    parser.add_argument("--goals", type=lambda text: text.split(","),
                        help="life missions only: comma separated goals, by default all that are not optional")
    args = parser.parse_args(argv)
    profiles = {MISSIONS[name].profile for name in args.missions}
    if len(profiles) != 1:
        parser.error("one run must use one physical layout")
    if args.fail and profiles != {"life-mock"}:
        parser.error("--fail requires life-mock")
    if args.goals and not profiles <= {"life-mock", "life-c1"}:
        parser.error("--goals requires a life mission")
    if args.driver == "astra" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("Astra requires a configured Responses API credential")
    from dexdemo.competition import CompetitionControl
    from dexdemo.testing import scripted_llm

    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        private = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix="rua-", dir="/tmp")))
        sock = str(private / "control.sock")
        control = CompetitionControl(args.output, profile=profiles.pop(), faults=args.fail)
        resources.callback(control.close)
        catalog = control.call("_competition_tools")
        (control.output / "tools.json").write_text(
            json.dumps(catalog["tools"], ensure_ascii=False, indent=2), encoding="utf-8")
        server = control.serve(sock)
        resources.callback(server.server_close)
        resources.callback(server.shutdown)
        env = {"DEXDEMO_AGENT_PROFILE": "competition", "DEXDEMO_SOCKET": sock,
               "DEXDEMO_MODEL": "gpt-6.2-astra", "DEXDEMO_LLM_LABEL": "astra-responses"}
        if args.driver == "scripted":
            endpoint, url = scripted_llm.start(choose=scripted_decider(args.missions))
            resources.callback(endpoint.server_close)
            resources.callback(endpoint.shutdown)
            env.update(OPENAI_API_KEY="offline-fixture", OPENAI_BASE_URL=url,
                       DEXDEMO_MODEL="scripted-not-gpt", DEXDEMO_LLM_LABEL="scripted-not-gpt")
        resources.enter_context(patch.dict(os.environ, env))
        missions = [MISSIONS[name] for name in args.missions]
        goals_note = "本次只需完成：" + "、".join(args.goals) + "。" if args.goals else ""
        result = asyncio.run(run_task([m.prompt + goals_note for m in missions], sock, args.output,
                                      # One native lid attempt already takes many minutes.
                                      timeout_s=14400 if control.profile == "life-c1" else 1800,
                                      verdict_tool=[m.verifier for m in missions],
                                      verdict_args=[{"goals": args.goals} if args.goals else dict(m.goal)
                                                    for m in missions]))
        manifest = {"driver": args.driver, "missions": args.missions, "profile": control.profile,
                    "agent_log": str(Path(result["log"]).resolve()), "catalog": "tools.json",
                    "inputs": {m: ("worker_c_rgbd_worker_b_sam_replay" if m == "spoon-observation"
                                   else "state_machine_no_physics" if m == "life-mock"
                                   else "known_simulation_geometry") for m in args.missions}}
        (control.output / "run.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if control.profile.startswith("life-"):
            for turn in result["turns"]:
                report(control, turn)
        return 0 if result["all_tasks_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
