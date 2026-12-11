"""Build pending, capture-bound artifacts for the reviewed #53 C1 box experiment."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from dexdemo.perception.rgbd import load_observation
from dexdemo.perception.semantic_observation import (
    FrameBinding, ModelProvenance, SemanticObservation, SemanticQuery, save_semantic_observation,
)
from scripts.perception.sem42_predict import CHECKPOINT_SHA256, META_REVISION, checksum
from scripts.perception.sem53_astra import MODEL, PLAN_HASH, jobs, verify
from scripts.perception.sem53_associate import apply

CONTEXT = "9f04da384be907a001a9a57f9c1547cdb1bbb2988bd3ad8e780ef0680a612c5a"
SAM_REPORT = "53cc60a04a06d4d365d869a05d2cac40a5c9ef459e162959f188fc44a4f08eaa"
POLICY = "f41a6a76b33257c8ca1bfd54747a1800e192f13a374f0d74ef651a1cf8c53b69"
SCOPE = "frozen-c1-offline-plate-observation"
CALIBRATION = "simulation-capture"


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def build(data, portable, output):
    context = json.loads(verify((portable/"relative-context.json").read_bytes(), CONTEXT))
    acquisitions = {r["id"]: r for r in context["rows"]}
    sam = data/"zones/sam"
    report = json.loads(verify((sam/"report.json").read_bytes(), SAM_REPORT))
    records = [r for r in map(json.loads, verify((sam/"rows.jsonl").read_bytes(), report["rows_sha256"]).splitlines())
               if r["arm"] == "box"]
    profile = Path("config/perception/sem53-association.json")
    thresholds = json.loads(verify(profile.read_bytes(), POLICY))["thresholds"]
    plan = data/"c1-plan.json"
    images = portable/"frozen/inputs/images"
    prompts = [(row, prompt) for arm, row, _, prompt in jobs(plan, images, None, zones=True) if arm == "box"]
    recipe = dict(schema="sem45-astra-box-1", scope=SCOPE, astra_model=MODEL, cloud_weights=None,
                  environment="archived-c1-zones", plan_sha256=PLAN_HASH, sam_report_sha256=SAM_REPORT,
                  capture_index_sha256=CONTEXT, association_policy_sha256=POLICY,
                  association_code_sha256=checksum(Path("dexdemo/perception/semantic_association.py")),
                  revision=META_REVISION, checkpoint_sha256=CHECKPOINT_SHA256,
                  request=dict(detail="high", reasoning="medium", max_output_tokens=2048))
    provenance = ModelProvenance("Astra locator / Meta SAM 3.1 Multiplex", META_REVISION, CHECKPOINT_SHA256, recipe)
    output.mkdir(parents=True, exist_ok=False)
    write(output/"recipe.json", recipe)
    index = []
    timings = []
    for (req, prompt), row in zip(prompts, records, strict=True):
        if any(row[k] != v for k, v in req.items()):
            raise ValueError("SAM request differs from frozen plan")
        rid = row["id"]
        src = acquisitions[rid]
        frame_path = portable/src["observation"]
        if checksum(frame_path) != src["observation_sha256"] or src["query"] != row["query"]:
            raise ValueError("capture provenance mismatch")
        frame = load_observation(frame_path)
        with Image.open(images/(row["image_sha256"]+".png")) as png:
            if not np.array_equal(frame.rgb, np.asarray(png.convert("RGB"))):
                raise ValueError("RGB differs from acquisition")
        api_path = data/"zones/api"/("box-"+rid+".json")
        api = json.loads(api_path.read_bytes())
        if api["prompt"] != prompt or any(api[k] != v for k,v in recipe["request"].items()):
            raise ValueError("Astra prompt/config mismatch")
        assignments, detections, lineage, associate_ms = apply(row, sam, api_path, thresholds)
        publish_start = perf_counter()
        role = "part" if src["parent"] else "negative" if src["label"] in ("scissors", "oven_mitt") else "object"
        query = SemanticQuery(role, req["query"], src["label"], src["parent"])
        binding = FrameBinding.from_frame(frame, CALIBRATION)
        obs = SemanticObservation(binding, provenance, (query,), tuple(detections.values()))
        artifact = output/(rid+".npz")
        save_semantic_observation(artifact, obs)
        sidecar = output/(rid+".json")
        write(sidecar, dict(proposals=row["proposals"], assignments=assignments, lineage=lineage,
                            locator=row["locator_status"], raw_response_sha256=row["api_sha256"],
                            prompt_sha256=sha256(prompt.encode()).hexdigest(), sam_status=row["result"]["status"],
                            api_seconds=row["api_seconds"], sam_ms=row["sam_wall_ms"]))
        index.append(dict(case=rid, scene=src["scene"], image=src["view"], query=asdict(query),
                          capture=src["observation"], capture_sha256=src["observation_sha256"],
                          semantic_sha256=checksum(artifact), semantic_digest=obs.digest,
                          observation_digest=binding.observation_digest, lineage_sha256=checksum(sidecar)))
        timings.append(dict(request=rid, association_ms=associate_ms, api_s=row["api_seconds"],
                            sam_ms=row["sam_wall_ms"], publish_ms=(perf_counter()-publish_start)*1000))
    write(output/"timings.json", timings)
    write(output/"manifest.json", dict(schema="sem45-index-1", rows=index))
    write(output/"report.json", dict(schema="sem45-candidate-1", scope=SCOPE,
                                    manifest_sha256=checksum(output/"manifest.json"),
                                    recipe_sha256=checksum(output/"recipe.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "portable", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.portable, args.output)
