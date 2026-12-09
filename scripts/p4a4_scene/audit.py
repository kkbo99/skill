"""Offline integrity checks. Run from repository root."""
import hashlib
from pathlib import Path
import zipfile
import cv2

root = Path('docs/evidence')
for prefix in ('p4a2','p4a3'):
    entries = (root/prefix/'SHA256SUMS').read_text().splitlines()
    for entry in entries:
        digest,name = entry.split(maxsplit=1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    print(prefix,len(entries),'unchanged')
for clip in sorted(root.glob('p4a4*/*.mp4')):
    stream = cv2.VideoCapture(str(clip))
    frames = 0
    while stream.read()[0]:
        frames += 1
    if not frames or frames!=int(stream.get(cv2.CAP_PROP_FRAME_COUNT)):
        raise ValueError(clip)
    print(clip,frames,stream.get(cv2.CAP_PROP_FPS))
    stream.release()
archives = list(root.glob('p4a4*/**/*.npz'))
for path in archives:
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise ValueError(path)
print(len(archives),'NPZ archives passed CRC')
