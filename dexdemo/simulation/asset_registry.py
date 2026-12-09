"""Versioned filesystem cache and selected-member import for simulation assets."""
from dataclasses import dataclass
from hashlib import sha256
from io import RawIOBase
import json
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile


MANIFEST = Path(__file__).resolve().parents[2]/"config/simulation/real_assets.json"


def verify(path, digest):
    with Path(path).open("rb") as source:
        from hashlib import file_digest
        observed = file_digest(source, "sha256").hexdigest()
    if observed != digest:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return observed


def tar_member(path, member):
    with tarfile.open(path, "r:gz") as bundle:
        info = bundle.getmember(member)
        if not info.isfile() or info.size > 64*1024**2:
            raise ValueError(f"{member}: expected bounded regular tar member")
        return bundle.extractfile(info).read()


class HttpRangeZip(RawIOBase):
    """Seekable ZIP input that rejects a server's full-archive fallback."""
    def __init__(self, url, size):
        self.url, self.size, self.offset = url, size, 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        position = (0, self.offset, self.size)[whence] + offset
        if not 0 <= position <= self.size:
            raise ValueError("ZIP seek outside archive")
        self.offset = position
        return position

    def read(self, size=-1):
        size = self.size-self.offset if size < 0 else min(size, self.size-self.offset)
        if size == 0:
            return b""
        if size > 32*1024**2:
            raise ValueError("ZIP read would exceed selected-member limit")
        a, b = self.offset, self.offset+size-1
        join = "&" if "?" in self.url else "?"
        request = Request(f"{self.url}{join}chunk={a}-{b}", headers={"Range": f"bytes={a}-{b}"})
        with urlopen(request, timeout=45) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {a}-{b}/{self.size}":
                raise ValueError("upstream did not honor the pinned ZIP byte range")
            data = response.read(size+1)
        if len(data) != size:
            raise ValueError("upstream returned a truncated ZIP range")
        self.offset += size
        return data


@dataclass(frozen=True)
class Asset:
    id: str
    category: str
    split: str
    kind: str
    license: str
    provenance: dict
    acquisition: dict
    physical: dict
    geometry: dict
    regions: dict


class AssetRegistry:
    def __init__(self, cache, manifest=MANIFEST):
        self.cache = Path(cache)
        rows = json.loads(Path(manifest).read_text())["assets"]
        self.entries = {}
        for row in rows:
            asset = Asset(**row)
            if (not re.fullmatch(r"[a-z0-9_]+", asset.id) or asset.id in self.entries
                    or asset.split not in {"development", "validation", "unseen_test"}
                    or not asset.license or urlparse(asset.acquisition["url"]).scheme != "https"):
                raise ValueError("invalid registry entry")
            self.entries[asset.id] = asset

    @staticmethod
    def _write(path, data, digest):
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{path}: SHA-256 mismatch")
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(data)
            temp_path = Path(temp.name)
        temp_path.replace(path)

    def fetch(self, asset_id):
        asset = self.entries[asset_id]
        settings = asset.acquisition
        folder = self.cache/asset.id
        folder.mkdir(parents=True, exist_ok=True)
        members = settings["members"]
        paths = {name: folder/name for name in members}
        for name in paths:
            if Path(name).name != name:
                raise ValueError("unsafe cache member name")
        missing = [name for name, path in paths.items() if not path.exists()]
        for name, path in paths.items():
            if path.exists():
                verify(path, members[name]["sha256"])
        if not missing:
            return paths
        if settings["format"] == "tar":
            bundle = folder/"source.tgz"
            if not bundle.exists():
                with urlopen(settings["url"], timeout=45) as response:
                    self._write(bundle, response.read(32*1024**2+1), settings["sha256"])
            verify(bundle, settings["sha256"])
            for name in missing:
                member = members[name]
                self._write(paths[name], tar_member(bundle, member["path"]), member["sha256"])
        elif settings["format"] == "range_zip":
            with ZipFile(HttpRangeZip(settings["url"], settings["size"])) as archive:
                for name in missing:
                    member = members[name]
                    info = archive.getinfo(member["path"])
                    if info.is_dir() or info.file_size > 32*1024**2:
                        raise ValueError("oversized ZIP member")
                    self._write(paths[name], archive.read(info), member["sha256"])
        else:
            raise ValueError("unknown asset transport")
        return paths


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("asset", nargs="+")
    args = parser.parse_args()
    registry = AssetRegistry(args.cache)
    for name in args.asset:
        print(name, *(str(path) for path in registry.fetch(name).values()))
