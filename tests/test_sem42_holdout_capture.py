"""Non-rendering checks for the predefined independent semantic fixture."""
import json
from pathlib import Path

import numpy as np

from scripts.perception import sem42_holdout_capture


def test_holdout_layouts_compile_with_distinct_novel_objects():
    fixture = sem42_holdout_capture.CONFIG
    matrix = json.loads(fixture.read_bytes())
    (first, _), (second, _) = [
        sem42_holdout_capture.build_scene(matrix, scene)
        for scene in matrix["cases"]
    ]
    first_names = {first.geom(i).name for i in range(first.ngeom)}
    second_names = {second.geom(i).name for i in range(second.ngeom)}

    assert {"dishcloth", "bin_shell_proxy", "lid_proxy"} <= first_names & second_names
    assert {"stapler_top", "stapler_base", "stapler_hinge"} <= first_names - second_names
    assert "sponge" in second_names - first_names
    assert not np.allclose(first.geom("dishcloth").pos, second.geom("dishcloth").pos)


def test_holdout_query_frames_match_paired_capture_layouts():
    fixture = json.loads(sem42_holdout_capture.CONFIG.read_bytes())
    prompts = json.loads(Path("config/perception/sem42-holdout.json").read_bytes())
    assert {case["scene"] for case in prompts["cases"]} == {case["id"] for case in fixture["cases"]}
    for query in prompts["cases"]:
        assert query["images"] == ["00-fixed", "00-wrist", "01-fixed", "01-wrist"]
