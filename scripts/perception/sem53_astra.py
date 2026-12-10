"""Run the frozen C1 image-only Astra experiment. The offline evaluator owns its labels."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import time

from PIL import Image

MODEL = "gpt-6.2-astra"
ENDPOINT = "https://api.openai.com/v1"
PLAN_HASH = "32938f7c38b39d83d57f6c6737191d4ed9ac439c362c19afee4e2e859d777d52"
REVIEW_HASH = "a6e6373fc4206142731e75f0ffdc2c7cc666a406287f35cd2424022b8734c592"


def verify(data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError("frozen evidence mismatch")
    return data


def record(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def enum(*values):
    return dict(type="string", enum=list(values))


def schema(arm):
    string = {"type": "string"}
    if arm == "review":
        return record(dict(decision=enum("yes", "no", "unknown"), observed=string))
    instance = record(dict(local_id=string, coordinates=dict(type="array", items={"type": "integer"}),
                           evidence=string, parent_ambiguity=string))
    return record(dict(status=enum("found", "absent", "unknown"), instances=dict(type="array", items=instance)))


def validate(value, arm, width, height):
    if arm == "review":
        if value["decision"] not in ("yes", "no", "unknown") or not value["observed"].strip():
            raise ValueError("invalid review")
        return value
    items = value["instances"]
    if value["status"] not in ("found", "absent", "unknown") or (value["status"] == "found") != bool(items):
        raise ValueError("inconsistent discovery state")
    ids = set()
    for item in items:
        key, xy = item["local_id"], item["coordinates"]
        if (not key.strip() or key in ids or not item["evidence"].strip()
                or any(type(v) is not int for v in xy)):
            raise ValueError("invalid candidate")
        ids.add(key)
        if arm == "point":
            valid = len(xy) == 2 and 0 <= xy[0] < width and 0 <= xy[1] < height
        else:
            valid = len(xy) == 4 and 0 <= xy[0] < xy[2] <= width and 0 <= xy[1] < xy[3] <= height
        if not valid:
            raise ValueError("coordinate outside native image")
    return value


def image_block(path, digest, size):
    data = verify(path.read_bytes(), digest)
    with Image.open(BytesIO(data)) as im:
        if im.format != "PNG" or im.size != tuple(size) or im.mode != "RGB":
            raise ValueError("unexpected image properties")
    return dict(type="input_image", detail="high", image_url="data:image/png;base64," + base64.b64encode(data).decode())


CONTEXT_PATH = Path(__file__).resolve().parents[2] / "config/perception/sem53-environment-c1-v1.json"
# Preserve the exact prefix (including the separator) for the historical --zones arm.
ZONE_CONTEXT = json.loads(CONTEXT_PATH.read_bytes())["table_zones"] + " "
REVIEW_PROMPT = 'The first image shows the whole scene. The second is a candidate crop from it. Does the central subject in the second image visibly match this target: {query}? Distinguish functional parts from the whole object. Answer unknown for insufficient visual evidence. Output only a JSON object with keys "decision" ("yes", "no", or "unknown") and "observed" (brief visual evidence).'


def context_prefix(config, query, view):
    if view.get("layout") != config["layout"] or query not in config["task_queries"]:
        return ""
    camera = config["views"].get(view.get("camera"))
    if camera is None:
        return ""
    zone = config["table_zones"] + " " if camera["use_table_zones"] else ""
    return zone + camera["guidance"] + " "


def jobs(plan, images, presentations, *, zones=False, context_mode=None, views=None, config=None):
    if context_mode not in (None, "general", "competition") or (zones and context_mode):
        raise ValueError("unexpected or conflicting context mode")
    if context_mode == "competition" and config is None:
        config = json.loads(CONTEXT_PATH.read_bytes())
    index = json.loads(verify(plan.read_bytes(), PLAN_HASH))
    for arm in ("point", "box"):
        for row in index["queries"]:
            dims = row["width"], row["height"]
            block = image_block(images / (row["image_sha256"] + ".png"), row["image_sha256"], dims)
            form = ("one interior pixel [x,y] on the visible target" if arm == "point" else
                    "a tight half-open box [left,top,right,bottom] around the visible target")
            prompt = (f"Find all visibly matching instances of this target: {row['query']}. "
                      f"The original image is {dims[0]} by {dims[1]} pixels, origin top left. "
                      f"For each candidate give {form} in original pixels, a unique local ID, brief visible "
                      "evidence, and any ambiguity about the parent or part. Use absent if visibly absent, "
                      "unknown if evidence is insufficient. For both return an empty list.")
            prefix = ZONE_CONTEXT if zones else ""
            if context_mode == "competition":
                view = (views or {}).get(row["image_sha256"], {})
                prefix = context_prefix(config, row["query"], view)
            yield arm, row, [block], prefix + prompt
    if zones or context_mode:
        return
    if presentations is None:
        raise ValueError("historical review requires --presentations")
    reviews = verify((presentations / "requests.jsonl").read_bytes(), REVIEW_HASH)
    review = {r["id"]: r for r in map(json.loads, reviews.splitlines())}
    for key in index["review_ids"]:
        row = review[key]
        blocks = [image_block(presentations / view["file"], view["sha256"], view["size"]) for view in row["views"]]
        yield "review", row, blocks, REVIEW_PROMPT.format(query=row["query"])


def run(args):
    context = {}
    config = views = None
    if args.context_mode == "competition":
        raw = (args.environment_context or CONTEXT_PATH).read_bytes()
        config = json.loads(raw)
        context = dict(environment_version=config["version"], environment_sha256=sha256(raw).hexdigest())
        if args.views:
            raw = args.views.read_bytes()
            views = json.loads(raw)
            context["views_sha256"] = sha256(raw).hexdigest()
    elif args.views or args.environment_context:
        raise ValueError("--views and --environment-context require competition mode")
    tasks = list(jobs(args.plan, args.images, args.presentations, zones=args.zones,
                      context_mode=args.context_mode, views=views, config=config))
    # Fixed short prompt + schema, at most two PNGs <=800x500 each at high detail.
    # Reserve 32k input tokens charging even cache writes at $20/M, 2048 output at $40/M.
    reserve_per_attempt = (32000 * 20 + 2048 * 40) / 1e6
    expected, previous = (44, .665248) if args.zones else (51, .03)
    if args.context_mode:
        expected, previous = 44, 1.179608
    if len(tasks) != expected or math.ceil(reserve_per_attempt * expected + previous) > 50:
        raise ValueError("authorized budget or request count exceeded")
    if not args.live:
        print(f"Validated {expected} frozen requests.")
        return
    if args.key_file is None or args.output is None:
        raise ValueError("live requests require --key-file and --output")
    import openai
    args.output.mkdir(parents=True, exist_ok=False)
    client = openai.OpenAI(api_key=args.key_file.read_text().strip(), base_url=ENDPOINT, max_retries=0, timeout=90)
    def call(task):
        arm, row, blocks, prompt = task
        dest = args.output / (arm + "-" + row["id"] + ".json")
        start = time.monotonic()
        result = dict(arm=arm, id=row["id"], query=row["query"], image_sha256=row["image_sha256"],
                      status="invalid", prompt=prompt, detail="high", reasoning="medium", endpoint=ENDPOINT,
                      max_output_tokens=2048, sdk=openai.__version__, image_inputs=[
                          sha256(base64.b64decode(b["image_url"].split(",")[1])).hexdigest() for b in blocks])
        if args.context_mode:
            result.update(context_mode=args.context_mode, **context)
            if args.context_mode == "competition":
                view = (views or {}).get(row["image_sha256"], {})
                result["environment_applied"] = bool(context_prefix(config, row["query"], view))
                result["camera"] = view.get("camera")
                result["layout"] = view.get("layout")
        try:
            r = client.responses.create(model=MODEL, store=False, service_tier="default", reasoning={"effort":"medium"},
                max_output_tokens=2048, input=[dict(role="user", content=blocks+[dict(type="input_text",text=prompt)])],
                text={"format":dict(type="json_schema", name="semantic_"+arm, strict=True, schema=schema(arm))})
            result.update(raw=r.model_dump(mode="json"), request_id=r._request_id, model=r.model)
            if r.status != "completed" or not (r.model == MODEL or r.model.startswith(MODEL+"-")):
                raise ValueError("incomplete or unexpected model response")
            result.update(parsed=validate(json.loads(r.output_text),arm,row["width"],row["height"]),status="completed")
        except Exception as exc:
            result.update(error=type(exc).__name__, http=getattr(exc,"status_code",None), code=getattr(exc,"code",None))
        result["seconds"] = time.monotonic()-start
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False))
        tmp.rename(dest)
        print(arm, row["id"][:9], result["status"], flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(call,tasks[:44]))
        list(pool.map(call,tasks[44:]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plan","images"):
        cli.add_argument("--"+key, type=Path, required=True)
    for key in ("presentations", "output", "key-file", "views", "environment-context"):
        cli.add_argument("--" + key, type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--context-mode", choices=("general", "competition"),
                      help="run the point and box locators without historical review inputs")
    mode.add_argument("--zones", action="store_true", help="C1 zone-context localization comparison")
    cli.add_argument("--live", action="store_true")
    run(cli.parse_args())
