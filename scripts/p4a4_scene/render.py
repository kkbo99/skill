from dataclasses import asdict
from pathlib import Path
import json
import cv2
import mujoco as mj
import numpy as np
from dexdemo.simulation.scene import SceneBuilder,ElasticTweezers,surface_map

OUT = Path('docs/evidence/p4a4_scene')


def main():
    tool = ElasticTweezers()
    m,d,snapshot = SceneBuilder(tool).build()
    mapping = surface_map(tool,m,d)
    views = {}
    m.vis.headlight.ambient[:] = .65
    m.vis.headlight.diffuse[:] = .65
    for i in range(m.ngeom):
        if m.geom(i).name in tool.regions().values():
            m.geom_rgba[i,:3] = [.62,.76,.84]
    m.vis.global_.offwidth,m.vis.global_.offheight = 1024,600
    with mj.Renderer(m,600,1024) as renderer:
        for view,azimuth,elevation in [('A',90,-88),('B',65,-36),('C',245,-42)]:
            cam = mj.MjvCamera()
            mj.mjv_defaultFreeCamera(m,cam)
            cam.lookat[:] = [.06,0,.031]
            cam.distance,cam.azimuth,cam.elevation = .175,azimuth,elevation
            renderer.update_scene(d,camera=cam)
            image = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            labels = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            marks = {}
            for region,meta in mapping.items():
                mask = ((labels[:,:,0]==meta['geom_id']) &
                        (labels[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)))
                y,x = np.nonzero(mask)
                if len(x)<20:
                    continue
                p = np.argmin((x-x.mean())**2+(y-y.mean())**2)
                marks[region]=dict(x=int(x[p]),y=int(y[p]),pixels=len(x))
            for top in (True,False):
                group = sorted([k for k in marks if (marks[k]['y']<300)==top],
                               key=lambda k:marks[k]['x'])
                for j,k in enumerate(group):
                    mark = marks[k]
                    p = (mark['x'],mark['y'])
                    center = (int(.45*mark['x']+.55*(j+1)*1024/(len(group)+1)),85 if top else 505)
                    for color,width in [((8,21,34),5),((252,211,102),2)]:
                        cv2.line(image,center,p,color,width,cv2.LINE_AA)
                    cv2.circle(image,p,5,(255,209,74),-1)
                    cv2.circle(image,center,26,(12,30,46),-1,cv2.LINE_AA)
                    cv2.circle(image,center,26,(255,210,81),2,cv2.LINE_AA)
                    cv2.putText(image,k,(center[0]-18,center[1]+10),0,.91,(255,255,255),2,cv2.LINE_AA)
            cv2.putText(image,view,(30,52),0,1.2,(245,245,245),2,cv2.LINE_AA)
            if not cv2.imwrite(str(OUT/f'{view}.png'),image[:,:,::-1]):
                raise OSError(view)
            views[view]=dict(azimuth=azimuth,elevation=elevation,marks=marks)
    (OUT/'geometry.json').write_text(json.dumps(dict(snapshot=asdict(snapshot),regions=mapping,
                                                     views=views),indent=2))


if __name__=='__main__':
    main()
