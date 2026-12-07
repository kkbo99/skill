"""Run with python -m scripts.probe_planner against the local Fake service."""
import json
import os

from dexdemo.config import Config
from dexdemo.control import Control
from dexdemo.planning.client import Client
from dexdemo.planning.snapshot import probe


def main():
    control = Control(Config("config/mock"))
    try:
        control.start(authorize_mock=False)
        plan = probe(control, Client(("127.0.0.1", 8765), os.environ["PLANNING_TOKEN"]))
        print(json.dumps({"backend": plan.backend, "status": plan.status,
                          "report": plan.validation_report.model_dump(),
                          "artifact_hash": plan.artifact_hash, "arm_steps": control.robot.arm_steps}))
    finally:
        control.close()


if __name__ == "__main__":
    main()
