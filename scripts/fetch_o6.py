"""Fetch only pinned right-hand assets and verify Git blob IDs."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "docs/evidence/o6/assets.json").read_text())
base = "https://raw.githubusercontent.com/linker-bot/linker-sim-assets/" + manifest["commit"]


def fetch(item):
    name, expected = item
    dest = root / "assets/linker-sim-assets" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = dest.read_bytes() if dest.exists() else subprocess.check_output(
        ["curl", "-fsSL", "--retry", "4", "--max-time", "90", f"{base}/{name}"])
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
        raise ValueError(f"Git blob mismatch: {name}")
    if not dest.exists():
        dest.write_bytes(data)
    return hashlib.sha256(data).hexdigest() + "  " + name


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        for line in pool.map(fetch, manifest["files"].items()):
            print(line)
