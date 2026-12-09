"""Render a fresh rollout from the saved RGB estimate; compare integrated poses."""
import json
import subprocess
import cv2
import mujoco as mj
import numpy as np
from .bench import simulate, O6Grasp, observation, retrieve
from .suite import OUT
from .freeze import ROOT


def main():
    h = O6Grasp()
    name = 'v00'
    params = json.loads((ROOT/'cases.json').read_text())[name]
    plan = retrieve(h,observation(name,'rgb',params))[0]
    camera = mj.MjvCamera()
    camera.lookat[:] = [.015,0,.065]
    camera.azimuth,camera.elevation,camera.distance = 125,-15,.43
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    renderer = None
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x640',
           '-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
           str(OUT/'rgb_v00.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        def render(m,d,state,height,force):
            nonlocal renderer
            if renderer is None:
                m.vis.global_.offwidth,m.vis.global_.offheight = 960,640
                m.vis.headlight.ambient[:] = .65
                renderer = mj.Renderer(m,640,960)
            renderer.update_scene(d,camera=camera,scene_option=opt)
            image = renderer.render().copy()
            image[:55] = image[-54:] = (12,28,38)
            cv2.putText(image,f'O6    /    RGB + CONTACT    /    {state.upper()}     {d.time:.2f} s',
                        (24,36),0,.8,(156,231,224),2,cv2.LINE_AA)
            cv2.putText(image,f'Bottom {height*1000:.2f} mm     |     Hand normal {force:.2f} N',
                        (24,620),0,.75,(245,245,250),1,cv2.LINE_AA)
            proc.stdin.write(image.tobytes())
        try:
            trace,events,_ = simulate(h,params,plan,render)
            with np.load(OUT/'rgb_v00.npz') as saved:
                np.testing.assert_allclose(trace['qpos'],saved['qpos'],atol=1e-10,rtol=0)
            print(len(trace['time']),events)
        finally:
            if renderer is not None:
                renderer.close()
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')


if __name__=='__main__':
    main()
