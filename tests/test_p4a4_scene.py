import json
import pytest
import numpy as np

pytest.importorskip('mujoco')
from dexdemo.simulation.scene import SceneBuilder, ElasticTweezers, Box, surface_map
from scripts.p4a4_scene.ground import ground, hypotheses, OUT, unique_keys


def test_frames_and_faces():
    tool = ElasticTweezers()
    builder = SceneBuilder(tool)
    _,_,first = builder.build()
    m,d,second = builder.build(tool_offset=(.02,-.01,0,.25),stand_offset=(0,.01,0,-.1),
                              obstacles=(Box('block',(.2,0,0),(.01,.02,.03)),))
    assert second.revision==2 and second.scene_hash!=first.scene_hash
    assert second.asset_hash==first.asset_hash
    assert m.geom('obstacle_block').id>=0
    assert np.allclose(d.body('stand').xpos,second.stand_pose[:3])
    assert np.allclose(d.body('tool').xpos,second.tool_pose[:3])
    for region in surface_map(tool,m,d).values():
        assert len(region['faces'])==12
        for face in region['faces']:
            a,b,c = np.array(region['vertices'])[face['indices']]
            normal = np.cross(b-a,c-a)
            assert np.allclose(normal/np.linalg.norm(normal),face['normal'])
            assert normal@(a-region['center'])>0
    assert SceneBuilder(ElasticTweezers(stand_height=.028)).build()[2].asset_hash!=first.asset_hash
    with pytest.raises(ValueError):
        builder.build(obstacles=(Box('invalid',(0,0,0),(0,1,1)),))


@pytest.fixture
def archived_grounding():
    geometry, response = OUT / "geometry.json", OUT / "vlm.json"
    if not (geometry.is_file() and response.is_file()):
        pytest.skip("P4-A4 archived geometry and VLM record missing")
    return json.loads(geometry.read_text()), json.loads(response.read_text())


@pytest.mark.parametrize('change',[{'hold':[999]},{'hold':[18]},{'confidence':.6},
                                   {'evidence':['A']},{'avoid':[]},{'press':[52,64],'avoid':[18,29]}])
def test_reject_unsafe_regions(change, archived_grounding):
    geo, response = archived_grounding
    with pytest.raises(ValueError):
        ground(json.loads(response['raw'])|change,geo,response['provenance'])


def test_geometry_and_provenance(archived_grounding):
    geo, response = archived_grounding
    payload = json.loads(response['raw'])
    with pytest.raises(ValueError):
        ground(payload,geo,{})
    geo['regions']['37']['center'][0] += .001
    with pytest.raises(ValueError):
        ground(payload,geo,response['provenance'])
    with pytest.raises(ValueError):
        json.loads('{"hold":[],"hold":[37]}',object_pairs_hook=unique_keys)


def test_paired_evidence(archived_grounding):
    if not (OUT / "comparison.json").is_file():
        pytest.skip("P4-A4 archived paired comparison missing")
    sources = hypotheses()
    out = json.loads((OUT/'comparison.json').read_text())
    for label in sources:
        rows = [r for r in out['trials'] if r['provider']==label]
        assert len(rows)==10 and rows[-1]['reason']=='forbidden'
        assert rows[-2]['success'] and rows[-2]['pose'][-1]!=0
        valid = [r for r in rows[:8] if r['success']]
        assert min(valid,key=lambda r:r['cost'])==out['selected'][label]
        for row in valid:
            assert len(row['loaded_gaps_m'])==len(row['restored_m'])==5
            assert max(abs(np.array(row['loaded_gaps_m'])-.004))<.0005
            assert max(abs(np.array(row['restored_m'])-.012))<.0001
