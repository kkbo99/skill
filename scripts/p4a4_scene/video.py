"""Replay the selected grounded candidate in a fresh integration."""
import json
import subprocess
from contextlib import ExitStack
import cv2
import mujoco as mj
from .solve import OUT, simulate, hypotheses, ElasticTweezers


def main():
    selected = json.loads((OUT/'comparison.json').read_text())['selected']['vlm']
    if not selected:
        raise ValueError('no admitted VLM candidate')
    with ExitStack() as stack:
        cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
               '-s','640x480','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(OUT/'vlm.mp4')]
        proc = stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE))
        camera = mj.MjvCamera()
        option = mj.MjvOption()
        option.geomgroup[3] = 0
        renderer = None

        def frame(m,d,i,ctrl):
            nonlocal renderer
            if renderer is None:
                mj.mjv_defaultFreeCamera(m,camera)
                camera.lookat[:] = [.052,0,.075]
                camera.azimuth,camera.elevation,camera.distance = 115,-20,.306
                m.vis.headlight.ambient[:] = .7
                m.vis.global_.offwidth,m.vis.global_.offheight = 640,480
                renderer = stack.enter_context(mj.Renderer(m,480,640))
            renderer.update_scene(d,camera,scene_option=option)
            im = renderer.render()
            cv2.putText(im,f'VLM regions | {i/1000:.3f}s   {ctrl.state}   {ctrl.cycle}/5',
                        (10,30),0,.64,(250,250,250),2,cv2.LINE_AA)
            proc.stdin.write(im.tobytes())

        row = simulate(('vlm',hypotheses()['vlm'],selected['rank'],selected['pose'],
                        ElasticTweezers(),()),frame)
        if json.loads(json.dumps(row))!=selected:
            raise ValueError('replay differed from selected trajectory')
    if proc.returncode:
        raise RuntimeError('video encoding failed')
    print('Independent replay matched the full selected result')


if __name__=='__main__':
    main()
