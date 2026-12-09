"""Run on the pinned Dexonomy installation with one JSON input."""
import json
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from dexonomy.op.gen_grasp import GraspFilter
import dexonomy


class Contacts:
    def __init__(self,row):
        self.row = row

    def check_qpos_limit(self,thre):
        return self.row['excess']<=thre

    def get_contacts(self,threshold):
        contacts = [c for c in self.row['contacts'] if c['dist']<=threshold]
        ho = {k:np.array([c[k] for c in contacts]) for k in ['pos','normal','dist']}
        ho['bn1'] = [c['link'] for c in contacts]
        return ho,dict(dist=self.row['hh'])


def main():
    cfg = OmegaConf.load(Path(next(iter(dexonomy.__path__)))/'config/op/grasp.yaml').grasp.filter
    cfg.collision.ho_thre = -.002  # A2 soft-contact penetration gate
    seeds = json.loads(Path('seeds.json').read_text())
    for row in seeds:
        names = [c['link'] for c in row['contacts']]
        required = [[n for n in names if 'thumb' in n],[n for n in names if 'thumb' not in n]]
        info = dict(required_cbody=required,ext_wrench=np.array([0,0,-.5886,0,0,0]),
                    ext_center=np.array(row['center']))
        ok,c = GraspFilter(cfg,Contacts(row),'O6').forward(info)
        row['accepted'] = bool(ok and np.isfinite(c['wrench']).all())
        if row['accepted']:
            row['wrench'] = c['wrench'].tolist()
        print(row['index'],row['accepted'],names)
    Path('library.json').write_text(json.dumps(seeds,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
