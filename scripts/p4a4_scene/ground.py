"""Convert a bounded semantic hypothesis into geometric contact constraints."""
from dataclasses import dataclass,asdict
import json
from .render import OUT
from .vlm import inputs
from dexdemo.simulation.scene import ElasticTweezers,SceneBuilder,surface_map


@dataclass(frozen=True)
class Constraints:
    hold: tuple[str,...]
    press: tuple[str,...]
    avoid: tuple[str,...]
    asset_hash: str


def unique_keys(items):
    obj = dict(items)
    if len(obj)!=len(items):
        raise ValueError('duplicate JSON keys')
    return obj


def ground(payload,geometry,provenance):
    if provenance!=inputs():
        raise ValueError('stale views, prompt or model')
    tool = ElasticTweezers()
    m,d,snapshot = SceneBuilder(tool).build()
    if (snapshot.asset_hash!=provenance['asset'] or snapshot.scene_hash!=provenance['snapshot']
            or surface_map(tool,m,d)!=geometry['regions']):
        raise ValueError('stale geometry')
    if set(payload)!={'hold','press','avoid','confidence','evidence','explanation','ambiguity'}:
        raise ValueError('unexpected hypothesis format')
    confidence = payload['confidence']
    if type(confidence) not in (float,int) or not .7<=confidence<=1:
        raise ValueError('uncertain hypothesis')
    views = payload['evidence']
    if not isinstance(views,list) or not all(type(v)==str and v in geometry['views'] for v in views):
        raise ValueError('unknown views')
    seen = set()
    names = {}
    for key in ('hold','press','avoid'):
        region_ids = payload[key]
        if not isinstance(region_ids,list) or not region_ids:
            raise ValueError('missing regions')
        group = []
        for label in region_ids:
            if type(label)!=int or label in seen or label not in tool.regions():
                raise ValueError('unknown or conflicting ID')
            if sum(str(label) in geometry['views'][v]['marks'] for v in set(views))<2:
                raise ValueError('insufficient visibility')
            seen.add(label)
            group.append(geometry['regions'][str(label)]['geom'])
        names[key] = tuple(sorted(group))
    if seen!=set(tool.regions()):
        raise ValueError('unassigned regions')
    # A physical veto, never a fallback that fills missing predictions.
    if set(names['avoid'])!={'left_tip','right_tip'} or any(
            int(m.geom(n).bodyid[0])!=m.body('tool').id for n in names['hold']):
        raise ValueError('tip conflict or compliant load-bearing region')
    return Constraints(**names,asset_hash=snapshot.asset_hash)


def hypotheses():
    geo = json.loads((OUT/'geometry.json').read_text())
    response = json.loads((OUT/'vlm.json').read_text())
    vlm = ground(json.loads(response['raw'],object_pairs_hook=unique_keys),geo,response['provenance'])
    manual = Constraints(('grip',),('left_pad','right_pad'),('left_tip','right_tip'),
                         geo['snapshot']['asset_hash'])
    return {'manual':manual,'vlm':vlm}


if __name__=='__main__':
    print(json.dumps({k:asdict(v) for k,v in hypotheses().items()},indent=2))
