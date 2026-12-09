"""Render actual re-integrated states, verifying full trajectories."""
import json
import subprocess
import cv2
from .grasp import *


def render(row):
    m=model()
    name=row['name']
    states=np.load(OUT/f'{name}.npz')['states']
    cam=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,cam)
    cam.lookat[:]=[.048,0,.075]
    cam.azimuth,cam.elevation,cam.distance=116,-17,.28
    opt=mj.MjvOption()
    opt.geomgroup[3]=0
    m.vis.headlight.ambient[:]=.7
    m.vis.global_.offwidth,m.vis.global_.offheight=960,640
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x640',
         '-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/f'{name}.mp4')]
    frames=[]
    with mj.Renderer(m,640,960) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,d in run(m,row['x'],6200,1,row['mode'],row['target']-row['x'][7]):
            s=states[i]
            if not np.allclose(d.qpos,s[14:35],atol=1e-10,rtol=0):
                raise ValueError(f'dynamics mismatch at {i}')
            if i%40 or i==6200:
                continue
            renderer.update_scene(d,camera=cam,scene_option=opt)
            im=renderer.render().copy()
            phase=('APPROACH' if i<550 else 'CLOSE' if i<1100 else 'LIFT' if i<1700 else
                   'HOLD' if i<4800 else 'PRESS' if i<5400 else 'UNLOAD')
            if name=='open':
                phase='NO GRASP'
            im[:52]=im[-54:]=(16,26,39)
            cv2.putText(im,f'O6   /   {name.upper()}     +     {phase}                 {i/1000:.2f} s',
                        (24,35),0,.78,(167,236,223),2,cv2.LINE_AA)
            cv2.putText(im,f'Height {s[1]:.1f} mm    |    Slip {s[2]:.2f} mm    |    Gap {s[4]:.2f} mm    |    Grip links {int(s[5])}',
                        (20,620),0,.66,(240,245,250),1,cv2.LINE_AA)
            proc.stdin.write(im.tobytes())
            if i in (0,1080,3000,5320,6160):
                frames.append(cv2.resize(im,(480,320)))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoding failed')
    cv2.imwrite(str(OUT/f'{name}.jpg'),np.hstack(frames)[:,:,::-1])
    print(name,'6201 states verified, 155 frames',flush=True)


if __name__=='__main__':
    for row in json.loads((OUT/'results.json').read_text()):
        render(row)
