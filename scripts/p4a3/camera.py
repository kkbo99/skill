"""Orthographic inspection RGB from the separated start, plus a color/line estimator."""
import json
import cv2
import mujoco as mj
import numpy as np
from .freeze import ROOT, BASE
from scripts.p4a2.experiment import run, O6Grasp

SCALE = .24/480


def estimate(rgb):
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv,(3,95,10),(31,255,255))
    v,u = np.nonzero(mask)
    if len(u)<3000:
        raise ValueError('capsule not visible')
    points = np.column_stack([u+.5-320,240-v-.5])*SCALE
    center = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(points.T))
    axis = axes[:,1]
    if axis[1]<0:
        axis = -axis
    return [*center,float(np.arctan2(-axis[0],axis[1]))]


def image(renderer,d):
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    renderer.update_scene(d,scene_option=opt)
    for cam in renderer.scene.camera:
        cam.orthographic = 1
        cam.pos[:] = [0,0,.045]
        cam.forward[:] = [0,0,-1]
        cam.up[:] = [0,1,0]
        cam.frustum_center = 0
        cam.frustum_bottom,cam.frustum_top = -.12,.12
        cam.frustum_near,cam.frustum_far = .001,.5
    return renderer.render().copy()


def main():
    h = O6Grasp()
    trial = json.loads((BASE/'control.json').read_text())['source']
    folder = ROOT/'rgb'
    folder.mkdir(exist_ok=True)
    for name,params in json.loads((ROOT/'cases.json').read_text()).items():
        m,d = next(run(h,trial,**params))
        with mj.Renderer(m,480,640) as renderer:
            rgb = image(renderer,d)
        if not cv2.imwrite(str(folder/f'{name}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise OSError(name)
        print(name,estimate(rgb),flush=True)


if __name__=='__main__':
    main()
