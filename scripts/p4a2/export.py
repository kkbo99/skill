"""Human-readable copy of the baseline. NPZ files are the full-rate source."""
import csv
import cv2
import numpy as np
from .experiment import OUT

def main():
    with np.load(OUT/'normal.npz') as data:
        a = dict(data)
    with (OUT/'normal.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['time_s',*a['actuator_names'],*a['joint_names'][:-1],
                         'obj_x','obj_y','obj_z','qw','qx','qy','qz',
                         'bottom_m','slip_m','hand_normal_N','support_normal_N'])
        for i,t in enumerate(a['time']):
            writer.writerow([t,*a['ctrl'][i],*a['qpos'][i],a['height'][i],a['slip'][i],
                             a['hand_force'][i],a['support_force'][i]])
    for name in ('normal','open','early'):
        video = cv2.VideoCapture(str(OUT/f'{name}.mp4'))
        images = []
        n = 0
        while True:
            ok,frame = video.read()
            if not ok:
                break
            if n in (0,39,90,179):
                images.append(cv2.resize(frame,(480,320),interpolation=cv2.INTER_AREA))
            n += 1
        fps = video.get(cv2.CAP_PROP_FPS)
        video.release()
        if n!=180 or abs(fps-30)>.001:
            raise ValueError(name)
        print(name,n,fps)
        if name=='normal':
            sheet = np.vstack([np.hstack(images[:2]),np.hstack(images[2:])])
            if not cv2.imwrite(str(OUT/'preview.png'),sheet):
                raise OSError('preview')


if __name__=='__main__':
    main()
