"""Resumable ranged download, verified against the upstream LFS SHA-256."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

DATA = {
    "BODex": ("object_assets/DGN_2k_processed.tar.gz", 547813178,
              "4104b81bc5c01b458ad66be37b45f8e0a6d79c07258908cdc2a438c0119132ec"),
    "Dexonomy": ("DGN_5k_processed.tar.gz", 1554775603,
                 "dda297aee2d2779142da98d4037edd89616286129c85eb7395b96c46e03a6231"),
}


def download(name, root):
    remote, size, sha = DATA[name]
    base = os.getenv("HF_ENDPOINT", "https://huggingface.co")
    url = f"{base}/datasets/JiayiChenPKU/{name}/resolve/main/{remote}?download=true"
    parts = root / (name + "-parts")
    parts.mkdir(exist_ok=True, parents=True)
    chunk = 4 * 1024 * 1024

    def fetch(start):
        end = min(start + chunk, size) - 1
        dest = parts / str(start)
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            subprocess.run(["curl", "-fsSL", "--max-time", "240", "--retry", "3",
                            "--retry-all-errors", "-r", f"{start}-{end}", url, "-o", str(tmp)], check=True)
            if tmp.stat().st_size != end - start + 1:
                raise ValueError("server did not honor byte range")
            tmp.replace(dest)
        return dest

    with ThreadPoolExecutor(6) as pool:
        files = list(pool.map(fetch, range(0, size, chunk)))
    h = hashlib.sha256()
    archive = root / (name + ".tar.gz")
    with archive.with_suffix(".partial").open("wb") as out:
        for p in files:
            data = p.read_bytes()
            h.update(data)
            out.write(data)
    if h.hexdigest() != sha:
        raise ValueError("dataset SHA-256 mismatch")
    archive.with_suffix(".partial").replace(archive)
    print(name, sha, flush=True)


if __name__ == "__main__":
    download(sys.argv[1], Path(sys.argv[2]))
