"""Side-by-side playback from recorded simulation states only."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from scripts.p4b.validate import model

root = Path(__file__).resolve().parents[2] / 'docs/evidence/p4a4_b'
font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 20)
for name in ('scale006_0_15', 'scale008_3_13'):
    clips = [dict(np.load(root / f'{name}_{mode}.npz')) for mode in ('raw','refined')]
    g = np.load(root / f'{name}_refined_geometry.npz')
    m = model(dict(urdf_path=sys.argv[1], scale=g['scale']), g['radii'])
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 480
    m.geom_rgba[:len(g['links'])] = [.25,.55,.8,.70]
    m.geom_rgba[len(g['links']):] = [.98,.57,.15,1]
    m.vis.map.znear = .001
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = clips[1]['points'].mean(0) * .35
    cam.distance = .29
    cam.azimuth = 135
    cam.elevation = -22
    state = mj.MjData(m)
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x544',
           '-r','25','-i','-','-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(root / (name+'.mp4'))]
    with mj.Renderer(m, height=480, width=640) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j in range(0,3000,40):
            img = Image.new('RGB',(1280,544),(18,24,32))
            draw = ImageDraw.Draw(img)
            for k, clip in enumerate(clips):
                row = clip['trajectory'][j]
                state.mocap_pos[:] = clip['points']
                state.qpos[:] = row[1:8]
                mj.mj_forward(m, state)
                renderer.update_scene(state, camera=cam)
                img.paste(Image.fromarray(renderer.render()), (640*k, 36))
                label = ('Original grasp','Bounded closure')[k]
                draw.text((640*k+15,5), f'{label}    /    {name[:8]}    /    {row[0]:.2f} s', font=font)
                draw.text((640*k+15,518), f'Displacement {1000*np.linalg.norm(row[1:4]):.2f} mm    Contacts {int(row[9])}', font=font)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
