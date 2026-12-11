"""Bind user-confirmed life-task groups to the fixtures of the versioned C1 scene."""

from hashlib import sha256
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET


def competition_tasks(root=None):
    root = Path(root or os.environ["DEXDEMO_WORKER_C_ROOT"])
    config = (root / "config/simulation/life/layout.json").read_bytes()
    layout = json.loads(config)
    source = (root / "generated/scene.xml").read_bytes()
    tree = ET.fromstring(source)
    fixtures = layout["fixtures"]
    boxes = sorted(
        (v for v in fixtures if v["region"] == "tableware_storage_zone"),
        key=lambda v: v["position_table_m"][0],
    )
    groups = (("plate_1",), ("bowl_1",), ("cup_1", "spoon_1"))
    if len(boxes) != 3:
        raise ValueError("AmbiguousStorageFixtures")
    bound = {}
    unassigned = []
    for fixture in boxes:
        label = fixture.get("category_binding")
        if label is None:
            unassigned.append(fixture)
            continue
        labels = label if isinstance(label, list) else [label]
        names = {
            n if n.endswith("_1") else n + "_1" for n in labels if isinstance(n, str)
        }
        match = [group for group in groups if names == set(group)]
        if len(match) != 1 or any(name in bound for name in names):
            raise ValueError("AmbiguousStorageCategoryBinding")
        bound.update(dict.fromkeys(match[0], fixture["id"]))
    remaining = [group for group in groups if group[0] not in bound]
    for group, fixture in zip(remaining, unassigned, strict=True):
        bound.update(dict.fromkeys(group, fixture["id"]))
    bins = {
        v["category_binding"]: v["id"]
        for v in fixtures
        if v["region"] == "waste_sorting_zone"
    }
    if set(bins) != {"dry", "wet"} or len(set(bins.values())) != 2:
        raise ValueError("AmbiguousWasteBins")
    for obj in layout["waste_items"]:
        bound[obj["id"]] = bins[obj["category"]]
    sites = {s.get("name") for s in tree.iter("site")}
    bodies = {b.get("name") for b in tree.iter("body")}
    collector, rack, cloth = (
        layout[k]["id"] for k in ("collector", "cloth_rack", "cloth")
    )
    required = {v + "_interior" for v in bound.values()} | {
        v + "_lid_front_edge" for v in bins.values()
    }
    required.update((collector + "_interior", rack + "_hang_region", "debris_zone"))
    if (
        not required <= sites
        or not set(bound) <= bodies
        or tree.find(f".//flexcomp[@name='{cloth}']") is None
    ):
        raise ValueError("MissingCompetitionAsset")
    return dict(
        rule_status="user_confirmed",
        scene_sha256=sha256(source).hexdigest(),
        layout_sha256=sha256(config).hexdigest(),
        receiver_by_instance=bound,
        tableware_binding_source=(
            "simulation_assignment_left_to_right"
            if len(unassigned) == 3
            else "c1_labels_with_remaining_left_to_right"
            if unassigned
            else "c1_category_bindings"
        ),
        bin_lid_joints={v: v + "_hinge" for v in bins.values()},
        cleaning_after=["waste_sorted", "tableware_stored"],
        cleaning_sequence=[
            dict(action="take", object=cloth),
            dict(
                action="wipe_into",
                object=cloth,
                area="debris_zone",
                receiver=collector + "_interior",
            ),
            dict(action="hang", object=cloth, receiver=rack + "_hang_region"),
        ],
    )
