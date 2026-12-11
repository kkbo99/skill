"""Run the registered carton protocol on an isolated MuJoCo O6 wrist fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from dexdemo.planning import wa37_grasp
from dexdemo.simulation.wa37_session import SimulationStop
from dexdemo.toolbox import Toolbox

GRASP_ID = "o6_task_settled/6bc379728ec7aff70bd34608"
RECORD_SHA256 = "ae5a337f019234512892be3966dc9d09c8ec2259628d0dbdbcfd7612d678cd4b"


def run_fixture(folder):
    """The child process owns its generated library and physics evidence."""
    from scripts.wa37_wrist_audit import audit

    os.environ["WA37_GRASP_RUNS"] = str(folder)
    source = os.environ.get("SYS_INT_CARTON_INDEX")
    if not source:
        return dict(ok=False, reason="CartonCandidateIndexRequired")
    record = json.loads(Path(source).read_bytes())["entries"][GRASP_ID]["record"]
    if wa37_grasp.digest(record) != RECORD_SHA256:
        return dict(ok=False, reason="CartonCandidateHashMismatch")
    wa37_grasp.store_records([record])
    report = wa37_grasp.validate_grasp(grasp_id=GRASP_ID, scene_ref=record["scene_revision"],
                                       physical_profile=record["physics_profile"], seed=0)
    if "results" not in report:
        return report
    pointer = wa37_grasp.index_data()["entries"][GRASP_ID].get("validation")
    review = audit(record, folder / report["run_id"], folder / "audit", validation=pointer)
    ok = bool(review["accepted_wrist"] and not review["cases"]["open"]["lift"]["success"])
    return dict(ok=ok, reason=None if ok else "WristPhysicalGateFailed",
                scope=report["validation_scope"], observation_source=report["observation_source"],
                robot_motion_authorized=False, grasp_id=GRASP_ID, run_id=report["run_id"],
                record_sha256=RECORD_SHA256, results=report["results"],
                perturbation_world_m=report["perturbation_world_m"],
                source_report_sha256=review["source_report_sha256"],
                audit_sha256=wa37_grasp.file_hash(folder / "audit/audit.json"),
                reintegration_max_error={k: v["reintegration"]["max_abs_error"]
                                         for k, v in review["cases"].items()})


class CartonWristSession(Toolbox):
    mode = "simulation"
    operations = moving_operations = frozenset({"verify_carton_wrist"})

    def __init__(self, output):
        self.output = Path(output)
        self.faulted = False
        self.gw = SimulationStop(self)
        super().__init__(self.output / "wrist.sqlite", [{"verify_carton_wrist": self.verify}])

    def is_verified(self, name):
        return name == "verify_carton_wrist"

    def verify(self):
        """Lift, hold and release the carton on the isolated wrist and independently replay all controls."""
        folder = Path(tempfile.mkdtemp(prefix="carton-", dir=self.output)).resolve()
        with (folder / "worker.log").open("w") as log:
            child = subprocess.run([sys.executable, "-m", __name__, str(folder)], stdout=log,
                                   stderr=subprocess.STDOUT, cwd=wa37_grasp.BASE, timeout=240)
        if child.returncode:
            return dict(ok=False, reason="WristExperimentUnavailable", evidence_dir=folder.name)
        result = json.loads((folder / "result.json").read_bytes())
        return dict(result, evidence_dir=folder.name)


if __name__ == "__main__":
    output = Path(sys.argv[1])
    (output / "result.json").write_text(json.dumps(run_fixture(output), indent=2, allow_nan=False))
