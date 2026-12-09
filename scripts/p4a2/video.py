"""Render fresh dynamics and verify every integrated state against the saved trace."""
import json
import subprocess
import cv2
import numpy as np
import mujoco as mj
from .experiment import OUT, O6Grasp, run


def movie(row,trial):
    name = row['name']
    with np.load(OUT/f'{name}.npz') as archive:
        trace = {k:archive[k] for k in ('time','qpos','height','slip','hand_force')}
    sequence = run(O6Grasp(),trial,**row['params'])
    m,d = next(sequence)
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,camera)
    camera.lookat[:] = [.015,0,.065]
    camera.azimuth,camera.elevation,camera.distance = 125,-15,.43
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    m.vis.headlight.ambient[:] = .65
    m.vis.global_.offwidth,m.vis.global_.offheight = 960,640
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x640',
           '-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',
           str(OUT/f'{name}.mp4')]
    with mj.Renderer(m,640,960) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(2881):
            if i:
                _,d = next(sequence)
            if not np.allclose(d.qpos,trace['qpos'][i],rtol=0,atol=1e-10):
                raise ValueError(f'replay mismatch at {i}')
            if i%16 or i==2880:
                continue
            renderer.update_scene(d,camera=camera,scene_option=opt)
            im = renderer.render().copy()
            t = i/480
            phase = 'APPROACH' if t<.85 else 'CLOSE' if t<1.5 else 'LIFT' if t<2.2 else 'HOLD'
            if name=='open':
                phase='OPEN HAND'
            elif t>=(2.6 if name=='early' else 5.25):
                phase='RELEASE'
            im[:52] = im[-54:] = (14,24,35)
            label = f'O6    /    {name.upper()}     +     {phase}'
            cv2.putText(im,label,(24,35),0,.75,(159,229,224),2,cv2.LINE_AA)
            cv2.putText(im,f'{t:4.2f} s',(818,35),0,.75,(240,245,250),2,cv2.LINE_AA)
            slip = f"{trace['slip'][i]*1000:.2f} mm" if 1.5<=t<=5.25 else '--'
            text = f"Bottom {trace['height'][i]*1000:.1f} mm     |     Slip {slip}     |     Hand normal {trace['hand_force'][i]:.2f} N"
            cv2.putText(im,text,(24,620),0,.67,(245,245,250),1,cv2.LINE_AA)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')
    print(name, '2881 states matched', flush=True)


if __name__=='__main__':
    rows = json.loads((OUT/'results.json').read_text())
    trial = json.loads((OUT/'control.json').read_text())['source']
    for r in rows[:3]:
        movie(r,trial)
