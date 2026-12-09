"""Re-integrate before rendering two synchronized views of each full episode."""
import subprocess
import cv2
import numpy as np
import mujoco as mj
from .record import setup, CASES, OUT


def movie(name,case):
    m,seq=setup(case)
    trace=dict(np.load(OUT/f'{name}.npz'))
    main=mj.MjvCamera()
    zoom=mj.MjvCamera()
    for cam in (main,zoom):
        mj.mjv_defaultFreeCamera(m,cam)
    main.lookat[:]=[.052,0,.075]
    main.azimuth,main.elevation,main.distance=115,-20,.306
    zoom.azimuth,zoom.elevation,zoom.distance=148,-50,.075
    opt=mj.MjvOption()
    opt.geomgroup[3]=0
    m.vis.headlight.ambient[:]=.7
    m.vis.global_.offwidth,m.vis.global_.offheight=640,480
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x580',
         '-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/f'{name}.mp4')]
    frames=[]
    with mj.Renderer(m,480,640) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,d,c,o in seq:
            if not np.allclose(d.qpos,trace['qpos'][i],rtol=0,atol=1e-10):
                raise RuntimeError(f'replay mismatch {i}')
            if i%40 and c.state!='end':
                continue
            im=np.full((580,1280,3),(19,27,39),dtype=np.uint8)
            zoom.lookat[:]=(d.site('left_inner').xpos+d.site('right_inner').xpos)/2
            for k,cam in enumerate((main,zoom)):
                renderer.update_scene(d,camera=cam,scene_option=opt)
                im[50:530,k*640:(k+1)*640]=renderer.render()
            text=f'O6   /   {name.upper()}     +     {c.state.upper()}     {i/1000:.3f} s'
            cv2.putText(im,text,(18,34),0,.72,(160,234,222),2,cv2.LINE_AA)
            cv2.putText(im,f"Tip gap {trace['gap_mm'][i]:.2f} mm      Pad {o['pad']:.2f} N",(665,34),0,.7,(242,245,250),1,cv2.LINE_AA)
            slip=f"{trace['slip_mm'][i]:.2f} mm" if i>=1100 and name!='open' else '--'
            details=f"Grip links {o['links']}     Slip {slip}     Rail {o['rail']:.2f} N"
            if case['mode']=='cell':
                details+=f"      Cell rise {trace['cell_rise_mm'][i]:.1f} mm     Tips {o['tips'][0]:.3f} / {o['tips'][1]:.3f} N"
            else:
                details+=f"      Completed cycles  {c.cycle} / 5"
            cv2.putText(im,details,(18,565),0,.66,(244,245,250),1,cv2.LINE_AA)
            if i in (0,3000,5120,6400) or c.state=='end':
                frames.append(cv2.resize(im,(640,290)))
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('video encoding failed')
    assert i+1==len(trace['qpos'])
    if name in ('cycles','cell','drop','tip_only'):
        cv2.imwrite(str(OUT/f'{name}.jpg'),np.vstack(frames)[:,:,::-1])
    print(name,i+1,'states verified',flush=True)


if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or CASES:
        movie(name,CASES[name])
