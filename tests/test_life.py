from copy import copy
import json
import os
from pathlib import Path

import pytest

from dexdemo import competition_run
from dexdemo.competition import CompetitionControl, _CompetitionSession
from dexdemo.life import MAX_FAILURES, MISSION, next_action
from dexdemo.life_mock import LifeMock


def play(session, limit=60):
    """Run the shared ordering rule against a backend, as the scripted agent does."""
    steps, scene = [], session.call("ObserveScene", {})["data"]["scene"]
    while (step := next_action(scene)) is not None:
        assert len(steps) < limit, steps
        result = session.call(*step)
        steps.append((*step, result["ok"]))
        scene = result["data"]["scene"]
    return steps, scene


@pytest.fixture
def mock(tmp_path):
    made = []

    def make(*faults):
        made.append(LifeMock(tmp_path / str(len(made)), faults))
        return made[-1]
    yield make
    for session in made:
        session.close()


def test_full_mission_in_required_order(mock):
    steps, scene = play(mock())
    names = [name for name, _, _ in steps]
    # One move each to the waste, the tableware and the cloth, always right after a reach check.
    moves = [i for i, name in enumerate(names) if name == "MoveBase"]
    assert len(moves) == 3 and all(names[i - 1] == "CheckReach" for i in moves)
    assert all(ok for *_, ok in steps) and not scene["failures"]
    placed = [args["instance"] for name, args, _ in steps if name == "PlaceObject"]
    assert set(placed[:2]) == {"milk_carton_1", "banana_peel_1"} and len(placed) == 5
    assert "spoon_1" not in placed                             # optional, so only done on request
    assert [n for n in names if n not in ("CheckReach", "MoveBase")][-4:] == ["PickObject", "WipeSurface", "HangCloth", "VerifyMission"]


def test_an_optional_item_can_still_be_asked_for(mock):
    session = mock()
    assert "spoon_1" not in session.goals
    session.begin_mission(["spoon_1"])
    steps, _ = play(session)
    assert [a["instance"] for n, a, _ in steps if n == "PlaceObject"] == ["spoon_1"]
    assert steps[-1][0] == "VerifyMission" and steps[-1][2]


@pytest.mark.parametrize("fault, missing", [
    ("PickObject:bowl_1:9", {"bowl_1"}), ("PlaceObject:cup_1:9", {"cup_1"}),
    ("MoveBase:plate_1:9", {"plate_1"}),
    ("OpenLid:dry_waste_bin:9", {"milk_carton_1"}), ("WipeSurface:WipeSurface:9", {"table_clean"}),
    ("HangCloth:HangCloth:9", {"cloth_hung", "hand_empty"}),
    ("PickObject:cloth:9", {"table_clean", "cloth_hung"}),
])
def test_one_persistent_failure_leaves_the_rest_done_and_mission_unverified(mock, fault, missing):
    session = mock(fault)
    steps, scene = play(session)
    assert steps[-1][0] == "VerifyMission" and not steps[-1][2]
    goals = session.call("VerifyMission", {})["data"]["goals"]
    assert {name for name, row in goals.items() if row["status"] != "done"} == missing
    assert max(scene["failures"].values()) == MAX_FAILURES


def test_single_failure_is_retried_to_success(mock):
    steps, scene = play(mock("PickObject:plate_1:1", "WipeSurface:WipeSurface:1"))
    assert steps[-1] == ("VerifyMission", {}, True)
    assert scene["failures"] == {"plate_1": 1, "WipeSurface": 1}


def test_mock_rejects_physical_shortcuts(mock):
    session = mock()
    call = session.call
    pick = {"instance": "milk_carton_1"}
    place = {"instance": "milk_carton_1", "receiver": "dry_waste_bin"}
    assert call("PlaceObject", place)["reason_code"] == "VerifiedPayloadRequired"
    assert call("WipeSurface", {})["reason_code"] == "CleaningPrerequisitesIncomplete"
    assert call("HangCloth", {})["reason_code"] == "NoVerifiedClothGrasp"
    assert call("SkipItem", pick)["reason_code"] == "SkipRequiresFailure"
    assert call("VerifyMission", {})["reason_code"] == "MissionIncomplete"
    assert call("PickObject", pick)["reason_code"] == "OutOfReach"
    assert call("MoveBase", pick)["reason_code"] == "ReachCheckRequired"
    assert call("CheckReach", pick)["data"]["reach"] == "move" and call("MoveBase", pick)["ok"]
    assert call("PickObject", pick)["ok"]
    assert call("OpenLid", {"receiver": "dry_waste_bin"})["reason_code"] == "HandOccupied"
    assert call("PlaceObject", {**place, "receiver": "wet_waste_bin"})["reason_code"] == "TaskReceiverMismatch"
    assert call("PlaceObject", place)["reason_code"] == "LidOpeningRequired"
    result = call("ObserveScene", {})
    # The unreachable pick and the closed lid count against the item. Misordered calls do not.
    assert result["data"]["scene"]["failures"].get("milk_carton_1") == 2
    assert result["verification_level"] == "mock" and not result["verified"]


@pytest.mark.parametrize("fault", ["Fly:cup_1:1", "PickObject:cup:1", "PickObject:cup_1:0", "PickObject:cup_1:1:maybe"])
def test_invalid_fault_is_rejected(tmp_path, fault):
    with pytest.raises(ValueError):
        LifeMock(tmp_path, [fault])


def test_control_blocks_motion_until_uncertain_hand_is_observed(tmp_path):
    control = CompetitionControl(tmp_path, "life-mock", ["PickObject:cup_1:1:uncertain"])
    try:
        assert control.call("_begin_task")["ok"] and control.call("_mode")["mode"] == "mock"
        pick = {"instance": "cup_1"}
        assert control.call("CheckReach", pick)["ok"] and control.call("MoveBase", pick)["ok"]
        assert not control.call("PickObject", pick)["ok"]
        assert control.call("PickObject", pick)["reason_code"] == "SimulationStateUncertain"
        assert control.call("_verdict")["safety_stop"]
        assert control.call("ObserveScene")["data"]["scene"]["holding"] == "nothing"
        assert not control.call("_verdict")["safety_stop"]
        assert control.call("PickObject", pick)["ok"]
        assert not control.call("_verdict")["task_verified"]
        tools = {t["function"]["name"]: t["function"] for t in control.call("_competition_tools")["tools"]}
        assert set(tools) == {"ObserveScene", "OpenLid", "PickObject", "PlaceObject", "WipeSurface",
                              "HangCloth", "SkipItem", "CheckReach", "MoveBase", "VerifyMission", "safe_stop"}
        assert "bowl_1" in tools["PickObject"]["parameters"]["properties"]["instance"]["enum"]
        control.call("safe_stop", {"reason": "test"})
        assert control.call("_verdict")["mode"] == "mock"
        assert not control.call("ObserveScene")["ok"]
    finally:
        control.close()


def test_faults_never_reach_a_physical_profile(tmp_path):
    with pytest.raises(ValueError, match="life mock"):
        CompetitionControl(tmp_path, "life-c1", ["PickObject:cup_1:1"])


@pytest.mark.parametrize("extra, code", [([], 0), (["--fail", "PickObject:bowl_1:9"], 1)])
def test_one_command_reports_the_control_verdict(tmp_path, capsys, extra, code):
    argv = ["life-mock", "--driver", "scripted", "--output", str(tmp_path), *extra]
    assert competition_run.main(argv) == code
    result = json.loads(next(tmp_path.glob("agent-mock-*/result.json")).read_text())
    assert result["all_tasks_verified"] is (code == 0) and result["mode"] == "mock"
    assert result["turns"][0]["reason_code"] == (None if code == 0 else "MissionIncomplete")
    turn = json.loads(next(tmp_path.glob("competition-*/mission.json")).read_text())
    assert turn["progress"] == ("8/8" if code == 0 else "7/8")
    assert turn["evidence_level"] == "flow_only_no_physics" and turn["placement_verified"] is None
    if code:
        row = turn["goals"]["bowl_1"]
        assert row["status"] == "not_done" and row["last_failure"]["reason"] == "InjectedFault"
    assert "流程模拟，无物理" in capsys.readouterr().out


def test_mock_rules_match_the_c1_scene():
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("C1 scene not configured")
    from dexdemo.planning.wa37_c1_tasks import competition_tasks
    actual, rules = competition_tasks(), json.loads(Path(MISSION).read_text())
    assert set(rules.pop("optional")) <= set(actual["receiver_by_instance"])
    assert {key: actual[key] for key in rules} == rules


@pytest.mark.parametrize("shape", ['type="sphere" size=".1"', 'type="capsule" size=".1 .2" euler="0 90 0"',
                                   'type="mesh" mesh="tri"'])
def test_receiver_envelope_bounds_every_item_shape(shape):
    mj = pytest.importorskip("mujoco")
    import numpy as np
    from dexdemo.planning.wa37_landing import receiver_envelope
    model = mj.MjModel.from_xml_string(f"""<mujoco><asset>
        <mesh name="tri" vertex="0 0 0 .3 0 0 0 .2 0 0 0 .1"/></asset><worldbody>
        <site name="box" pos="1 0 0" size="1 1 1"/>
        <body pos="1 .5 0"><geom name="item" {shape}/></body></worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    lower, upper = receiver_envelope(model, data, 0, {model.geom("item").id})
    expected = {"sphere": ([-.1, .4, -.1], [.1, .6, .1]), "capsul": ([-.3, .4, -.1], [.3, .6, .1]),
                'mesh" ': ([0, .5, 0], [.3, .7, .1])}[shape[6:12]]
    np.testing.assert_allclose([lower, upper], expected, atol=1e-6)


ROBOT = """<mujoco><compiler angle="radian"/><option timestep=".001"/><worldbody>
    <geom name="wall" type="box" pos=".6 1.2 .5" size="1 .1 .5"/>
    <body name="wy_torso" pos=".6 -.3 1.05"><geom name="plate" type="box" size=".1 .04 .04"/></body>
    <body name="left_sdk_base" pos=".5 -.3 1.05"/><body name="right_sdk_base" pos=".7 -.3 1.05"/>
    </worldbody><actuator/></mujoco>"""


def mobile_model():
    mj = pytest.importorskip("mujoco")
    from xml.etree import ElementTree as ET
    from dexdemo.simulation.mobile_base import add_mobile_base
    xml = ET.fromstring(ROBOT)
    add_mobile_base(xml)
    return mj, mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def bare_base(mj, model):
    """A MobileBase without an arm: driving and collision only."""
    import numpy as np
    from dexdemo.simulation.mobile_base import AXES, MobileBase
    base = object.__new__(MobileBase)
    joints = [model.joint(n) for n in AXES]
    base.model, base.data = model, mj.MjData(model)
    base.q = np.array([j.qposadr[0] for j in joints])
    base.ctrl = np.array([model.actuator(n).id for n in AXES])
    base.limits = np.array([j.range for j in joints])
    base.speed = np.array([.25, .25, .5])
    base.geoms = {model.geom("plate").id, model.geom("mobile_base_chassis").id}
    mj.mj_forward(model, base.data)
    return base


def drive(base, route, reuse=None):
    from dexdemo.adapters.mujoco import MuJoCoAdapter, SimulationConfig, simulation_gateway
    from dexdemo.manipulation import Manipulator
    from dexdemo.simulation.mobile_base import AXES
    if reuse is None:
        config = SimulationConfig({
            "base": {"joints": list(AXES), "position_tolerance": .005},
            "limits": {"joints": {n: {"lower": float(lo), "upper": float(hi), "velocity": float(v), "effort": 1e6}
                                  for n, (lo, hi), v in zip(AXES, base.limits, base.speed)}},
            "safety": {"state_max_age_s": .3, "verified_skills": ["life_base"]}})
        adapter = MuJoCoAdapter(base.model, base.data, {"base": {n: n for n in AXES}}, None)
        adapter.observers = [lambda: (lambda hit: f"BaseCollision {hit}" if hit else None)(base.collision(base.data))]
        reuse = Manipulator(simulation_gateway(adapter, config), config)
    return reuse.drive(base.timed(route)), reuse


def test_mobile_base_keeps_the_mounted_pose_and_drives_to_a_goal():
    import numpy as np
    mj, model = mobile_model()
    base = bare_base(mj, model)
    np.testing.assert_allclose(base.data.body("wy_torso").xpos, [.6, -.3, 1.05])
    result, _ = drive(base, base.route(np.array([-.4, .2, .6])))
    assert result["ok"]
    np.testing.assert_allclose(base.pose, [-.4, .2, .6], atol=.002)


def test_mobile_base_refuses_a_blocked_goal_and_stops_on_contact():
    import numpy as np
    mj, model = mobile_model()
    base = bare_base(mj, model)
    goal = np.array([0., 1.5, 0.])
    with pytest.raises(ValueError, match="PregraspCollision"):
        base.route(goal)
    result, adapter = drive(base, np.array([base.pose, goal]))
    assert not result["ok"] and "wall" in result["reason"] and result["stopped"]
    reached = base.pose[1]
    for _ in range(500):                      # the stop holds the robot where it is
        mj.mj_step(model, base.data)
    assert abs(base.pose[1] - reached) < .05 and reached < 1.5
    again, _ = drive(base, np.array([base.pose, np.zeros(3)]), adapter)
    assert not again["ok"]                    # latched until an operator resets it


def test_preshape_keeps_the_validated_grip():
    pytest.importorskip("mujoco")
    from types import SimpleNamespace
    from dexdemo.planning.arm_grasp import FingerClosure
    from dexdemo.simulation.life_c1 import LifeC1
    closure = FingerClosure((0., 1.), ((0.,) * 6, (1.,) * 6), tuple("abcdef"))
    scene = SimpleNamespace(preshapes={"milk_carton_1": .3})
    started = LifeC1.preshape(scene, "milk_carton_1", closure)
    assert started.positions[-1] == closure.positions[-1] and started.channels == closure.channels
    assert 0 < started.positions[0][0] < 1
    assert LifeC1.preshape(scene, "plate_1", closure) is closure


CARRY = """<mujoco><compiler angle="radian"/><option timestep=".001"/><worldbody>
    <geom name="post" type="box" pos=".6 .6 1" size=".02 .02 .3"/>
    <body name="wy_torso" pos=".6 -.3 1.05"><geom name="plate" type="box" size=".1 .04 .04"/></body>
    <body name="left_sdk_base" pos=".5 -.3 1.05"/><body name="right_sdk_base" pos=".7 -.3 1.05"/>
    <body name="item" pos=".6 .2 1"><freejoint/><geom name="item" type="sphere" size=".05"/></body>
    </worldbody><actuator/></mujoco>"""


def test_a_carried_item_rides_the_base_and_its_collisions_count(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    monkeypatch.setitem(globals(), "ROBOT", CARRY)
    mj, model = mobile_model()
    base = bare_base(mj, model)
    item = model.body("item")
    rig = SimpleNamespace(tool=item.id, object_start=int(model.jnt_qposadr[item.jntadr[0]]),
                          object_geoms={model.geom("item").id})
    scratch = base.scratch()
    base.place(scratch, np.array([0., 0., np.pi / 2]), rig)
    np.testing.assert_allclose(scratch.body("item").xpos, [.1, -.3, 1.], atol=1e-6)
    ahead = np.array([0., .4, 0.])              # the empty robot clears the post, the item does not
    assert base.free(base.wide(), base.scratch(), ahead)
    assert not base.free(base.wide(rig), base.scratch(), ahead, rig)


def test_plans_keep_a_margin_from_the_hard_joint_limits():
    import numpy as np
    from dexdemo.planning.arm_ik import LIMIT_MARGIN, inset
    np.testing.assert_allclose(inset([[-1., 2.]]), [[-1 + LIMIT_MARGIN, 2 - LIMIT_MARGIN]])


@pytest.fixture
def judged(tmp_path):
    made = []

    def make(*faults, goals=None):
        made.append(_CompetitionSession(tmp_path / f"judged{len(made)}", "life-mock", faults))
        arguments = {} if goals is None else {"goals": goals}
        begun = made[-1].call("_begin_task", {"verdict_tool": {"name": "VerifyMission", "arguments": arguments}})
        return made[-1], begun
    yield make
    for session in made:
        session.close()


def test_verdict_is_measured_now_and_not_remembered(judged):
    session, _ = judged()
    play(session.sim)
    assert session.call("_verdict")["task_verified"]
    for op in ("CheckReach", "MoveBase", "PickObject"):
        assert session.call(op, {"instance": "bowl_1"})["ok"]
    verdict = session.call("_verdict")
    assert not verdict["task_verified"] and not verdict["evidence_ids"]
    assert verdict["goals"]["bowl_1"]["status"] == verdict["goals"]["hand_empty"]["status"] == "not_done"


def test_verdict_needs_no_request_from_the_agent_and_keeps_its_record(judged):
    session, _ = judged()
    scene = session.call("ObserveScene")["data"]["scene"]
    while (step := next_action(scene))[0] != "VerifyMission":
        scene = session.call(*step)["data"]["scene"]
    verdict = session.call("_verdict")
    assert verdict["task_verified"] and verdict["progress"] == "8/8"
    record = json.loads((Path(session.sim.output) / verdict["record"]).read_text())
    assert record["goals"] == verdict["goals"] and record["task_id"] == session.task_id


def test_new_task_starts_without_old_failures(judged):
    session, _ = judged("PickObject:bowl_1:2")
    _, scene = play(session.sim)
    assert scene["skipped"] == ["bowl_1"]
    assert session.call("_begin_task")["ok"]
    steps, scene = play(session.sim)
    assert steps[-1] == ("VerifyMission", {}, True) and not scene["failures"] and not scene["skipped"]


def test_task_goals_limit_both_the_work_and_the_verdict(judged):
    session, begun = judged(goals=["bowl_1"])
    assert begun["ok"]
    steps, _ = play(session.sim)
    assert [args["instance"] for name, args, _ in steps if name == "PickObject"] == ["bowl_1"]
    verdict = session.call("_verdict")
    assert verdict["task_verified"] and set(verdict["goals"]) == {"bowl_1", "hand_empty"}
    # The agent cannot narrow its own goals.
    assert session.call("VerifyMission", {"goals": ["hand_empty"]})["reason_code"] == "invalid_arguments"
    for bad in ([], ["fly"], "bowl_1", [["bowl_1"]]):
        assert judged(goals=bad)[1]["reason_code"] == "InvalidTaskVerifier"


def test_uncertain_hand_keeps_what_was_achieved(judged):
    session, _ = judged("PlaceObject:bowl_1:1:uncertain")
    scene = session.call("ObserveScene")["data"]["scene"]
    while scene["holding"] != "unknown":
        scene = session.call(*next_action(scene))["data"]["scene"]
    verdict = session.call("_verdict")
    assert verdict["safety_stop"] and not verdict["task_verified"]
    assert verdict["goals"]["plate_1"]["status"] == "done"
    assert verdict["goals"]["hand_empty"]["status"] == "unknown"


@pytest.fixture(scope="module")
def c1(tmp_path_factory):
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("C1 scene not configured")
    from dexdemo.simulation.life_c1 import LifeC1
    session = LifeC1(tmp_path_factory.mktemp("c1"))
    yield session
    session.close()


def carton_at(session, xyz, velocity=(0., 0., 0.)):
    """Diagnostic teleport. It tests the judge and is never evidence of a placement."""
    import mujoco as mj
    m, d = session.model, session.data
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    joint = m.joint(m.body_jntadr[m.body("milk_carton_1").id])
    q, v = joint.qposadr[0], joint.dofadr[0]
    d.qpos[q:q + 7] = [*xyz, 1., 0., 0., 0.]
    d.qvel[v:v + 3] = velocity
    mj.mj_forward(m, d)
    return mj, m, d


def test_c1_judge_requires_a_supported_still_and_released_item(c1):
    import numpy as np
    d, m = c1.data, c1.model
    inside = d.site("dry_waste_bin_interior").xpos.copy()
    carton_at(c1, inside, (0., 0., -2.))                       # falling through the bin
    before = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.time
    state = c1.measure()
    assert state["at"]["milk_carton_1"] == "table" and state["why"]["milk_carton_1"] == "Unsupported"
    for old, new in zip(before, (d.qpos, d.qvel, d.ctrl, d.time)):
        np.testing.assert_array_equal(old, new)                # judging leaves the timeline alone
    carton_at(c1, d.body("right_hand_base_link").xpos.copy())  # in the hand
    state = c1.measure()
    assert state["why"]["milk_carton_1"] == "TouchedByRobot" and "milk_carton_1" in state["hand"]


def test_c1_judge_accepts_an_item_that_really_settled(c1):
    import numpy as np
    inside = c1.data.site("dry_waste_bin_interior").xpos.copy()
    mj, m, d = carton_at(c1, inside - [0., 0., .03])
    seen = set()
    for _ in range(4000):
        mj.mj_step(m, d)
        if _ % 100 == 0:
            seen.add(c1.measure()["why"].get("milk_carton_1"))
    assert c1.measure()["at"]["milk_carton_1"] == "dry_waste_bin", (seen, c1.measure()["why"])
    c1.begin_mission(["milk_carton_1", "cloth_hung"])
    verdict = c1.judge()
    assert verdict["goals"]["milk_carton_1"]["status"] == "done"
    assert verdict["goals"]["cloth_hung"] == {"status": "unknown", "observed": "NotMeasurable",
                                              "last_failure": None}
    assert not verdict["complete"]
    record = json.loads((Path(c1.output) / verdict["record"]).read_text())
    d.qpos[:], d.qvel[:] = record["snapshot"]["qpos"], record["snapshot"]["qvel"]
    assert c1.judge()["goals"] == verdict["goals"]             # recomputed from the saved state


def test_c1_planning_sees_only_the_believed_items(c1):
    import numpy as np
    m, d = c1.model, c1.data
    carton_at(c1, [.6, .3, .9])
    wrong = c1.true_pose("milk_carton_1")
    wrong[0, 3] += .05
    exact, before = c1.perceive, d.qpos.copy()
    try:
        c1.perceive = lambda: {**exact(), "milk_carton_1": wrong}
        assert c1.look() is None
        believed = c1.estimated()
        body = m.body("milk_carton_1").id
        np.testing.assert_allclose(believed.xpos[body], wrong[:3, 3])
        np.testing.assert_array_equal(d.qpos, before)          # believing never moves the real item
        c1.perceive = lambda: {**exact(), "milk_carton_1": wrong}
        carton_at(c1, [.7, .2, .9])                             # moved without anyone looking again
        np.testing.assert_allclose(c1.estimated().xpos[body], wrong[:3, 3])
        c1.belief.clear()
        c1.perceive = lambda: {k: v for k, v in exact().items() if k != "milk_carton_1"}
        assert c1.look() == "ObjectNotLocated milk_carton_1"    # never filled in from the truth
    finally:
        del c1.perceive
        c1.belief.clear()


def pinched(load, noslip):
    """How far a block pinched with the C1 contact settings slides in 1 s, in mm, at a share of its friction limit."""
    import mujoco as mj
    grip, friction = 10., .8
    plate = '<geom type="box" size=".01 .02 .02" mass=".1"/>'
    m = mj.MjModel.from_xml_string(f'''<mujoco>
      <option timestep=".001" cone="elliptic" impratio="10" integrator="implicitfast" gravity="0 0 0"/>
      <default><geom friction="{friction} .005 .0001" solref=".005 1" solimp=".95 .99 .001" condim="4"/></default>
      <worldbody>
        <body><freejoint/><geom type="box" size=".03 .03 .05" mass="{2 * friction * grip * load / 9.81}"/></body>
        <body pos=".041 0 0"><joint name="a" type="slide" axis="-1 0 0" damping="50"/>{plate}</body>
        <body pos="-.041 0 0"><joint name="b" type="slide" axis="1 0 0" damping="50"/>{plate}</body>
      </worldbody>
      <actuator><motor joint="a"/><motor joint="b"/></actuator></mujoco>''')
    m.opt.noslip_iterations = noslip
    d = mj.MjData(m)
    d.ctrl[:] = grip
    for step in range(1500):
        if step == 500:
            m.opt.gravity[2], height = -9.81, d.qpos[2]
        mj.mj_step(m, d)
    return 1000 * (height - d.qpos[2])


def test_creep_removal_keeps_the_friction_limit(c1):
    iterations = c1.model.opt.noslip_iterations
    assert iterations > 0
    assert pinched(.5, 0) > .1 and abs(pinched(.5, iterations)) < .001     # inside the limit: no creep
    assert pinched(1.02, iterations) == pytest.approx(pinched(1.02, 0), rel=.01) and pinched(1.02, iterations) > 50


def test_c1_base_keeps_clear_of_the_scene(c1):
    import numpy as np
    from dexdemo.simulation.mobile_base import CLEARANCE
    base, model = c1.base, c1.base.wide()
    scratch = base.scratch()
    start = base.start_gaps(model, scratch)
    here = base.pose
    assert base.free(model, scratch, here, start=start)         # standing still is always allowed
    seen = set()
    for step in np.linspace(0, .6, 301):                        # drive into the table
        pose = here + [0, step, 0]
        touching = not base.free(model, scratch, pose, start=start)
        hit = base.collision(scratch) is not None
        assert touching or not hit                              # a near miss is refused before a hit
        seen.add((touching, hit))
    assert (True, False) in seen and (True, True) in seen and CLEARANCE > .005


def test_c1_arm_feels_a_push_from_its_own_torques(c1):
    import mujoco as mj
    import numpy as np
    from types import SimpleNamespace
    from dexdemo.simulation.wa37_arm_execution import vertical_load
    m, d = c1.model, copy(c1.data)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    palm = m.body("right_hand_base_link").id
    rig = SimpleNamespace(model=m, data=d, palm=palm,
                          arm_dofs=np.array([m.joint(f"right_j{i}").dofadr[0] for i in range(1, 8)]))

    def settled():
        loads = []
        for _ in range(600):
            mj.mj_step(m, d)
            loads.append(vertical_load(rig))
        return np.mean(loads[-100:])
    free = settled()
    d.xfrc_applied[palm, 2] = 10.                               # what a floor does to a lowered object
    assert free - settled() == pytest.approx(10., abs=1.5)
