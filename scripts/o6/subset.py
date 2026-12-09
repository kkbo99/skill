"""Extract the upstream four-scale example after checking the entire archive."""
from pathlib import Path
import hashlib
import sys
import tarfile

archive, out = map(Path, sys.argv[1:3])
h = hashlib.sha256()
with archive.open('rb') as f:
    for data in iter(lambda: f.read(1024*1024), b''):
        h.update(data)
if h.hexdigest() != "4104b81bc5c01b458ad66be37b45f8e0a6d79c07258908cdc2a438c0119132ec":
    raise ValueError("BODex data checksum mismatch")
name = "core_bottle_523cddb320608c09a37f3fc191551700"
prefix = (f"DGN_2k/processed_data/{name}/", f"DGN_2k/scene_cfg/{name}/floating/")
with tarfile.open(archive, "r|gz") as tar:
    for member in tar:
        if member.isfile() and member.name.startswith(prefix):
            path = out / member.name
            if not path.resolve().is_relative_to(out.resolve()):
                raise ValueError("unsafe archive path")
            path.parent.mkdir(parents=True, exist_ok=True)
            data = tar.extractfile(member).read()
            path.write_bytes(data)
            print(hashlib.sha256(data).hexdigest(), " ", member.name, sep="")
