import io
import tarfile

import pytest

pytest.importorskip("mujoco")


def test_download_digest_is_checked_before_use(tmp_path):
    from dexdemo.simulation.asset_registry import verify
    path = tmp_path/"scan.obj"
    path.write_bytes(b"mesh")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(path, "0"*64)


def test_ycb_archive_extracts_only_named_regular_members(tmp_path):
    from dexdemo.simulation.asset_registry import tar_member
    path = tmp_path/"scan.tgz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("scan/textured.obj")
        info.size = 3
        archive.addfile(info, io.BytesIO(b"obj"))
        link = tarfile.TarInfo("scan/escape")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside"
        archive.addfile(link)
    assert tar_member(path, "scan/textured.obj") == b"obj"
    with pytest.raises(ValueError):
        tar_member(path, "scan/escape")
