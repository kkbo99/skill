"""Resolve and verify BODex Shadow Hand Git LFS pointers only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess

REV = "06b9a3c90870d33bde9d6c665d4ed2819471407e"


def resolve(path):
    pointer = path.read_bytes()
    if not pointer.startswith(b"version https://git-lfs.github.com"):
        return
    oid = pointer.splitlines()[1].split(b":")[1].decode()
    url = f"https://media.githubusercontent.com/media/JYChen18/BODex/{REV}/{path}"
    data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "60", url])
    if hashlib.sha256(data).hexdigest() != oid:
        raise ValueError(path)
    path.write_bytes(data)
    print(oid, path, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(resolve, Path("src/curobo/content/assets/robot/shadow_hand/stl").glob("*.stl")))
