# -*- coding: utf-8 -*-
"""The image that ships must contain the code that is in the repository.

This is the defect that a rebuild silently avoided for three days.

The v10 fixes - the output-layer affine calibration, the new
``OUTPUT_IS_BIASED`` hypothesis, the C profile's learning rate, the
calibration hook in the round controller - landed in the working tree
on 2026-11-28 and were committed.  The image archive that was going
to be uploaded, however, had been built on 2026-11-25, **before** those
changes existed, and the two artefacts had **the same SHA256**:
``84474fc8...``  Both were called "v10".  Nothing in the build failed.
``--verify-only`` passed, because that check asks whether the archive
*is* a well-formed docker archive, not whether it holds the current
code.

The consequence would have been a submission that scored exactly the
old way: the platform would have run the old code, the two root-cause
fixes would never have been exercised, and the one remaining formal
attempt would have been spent on it.

So the image is checked against the working tree, here.  The check is
the one that was missing: **does the archive's project layer hold the
same bytes as the repository?**
"""
from __future__ import annotations

import hashlib
import io
import tarfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The archives the delivery references.  The unversioned name is what
# the platform's upload form and the package folder use; the versioned
# one is the local build product.
ARCHIVES = (
    "zhixun-engine-linux-amd64-v13.tar",
    "提交材料_20261125/02_Harness系统镜像/zhixun-engine-linux-amd64.tar",
)

# The files whose presence in the image is what the v10 fixes are.
# Each entry is (path inside the image, a marker that must appear).
V10_MARKERS = (
    ("app/contest_baselines/model.py", "def calibrate"),
    ("app/contest_baselines/adapters/hypotheses.py", "OUTPUT_IS_BIASED"),
    ("app/contest_baselines/adapters/profile_c.py", "def learning_rate"),
    ("app/contest_baselines/layers/controller/round.py", "_apply_calibration"),
    ("app/contest_baselines/strategies.py", "_epoch_step"),
)


def _project_layer(archive: tarfile.TarFile):
    """The layer that carries ``/app``.

    The archive holds the base image's layers as well, so the search
    is for the one that contains the submission's own files.
    """
    for name in archive.getnames():
        if not name.endswith("/layer.tar"):
            continue
        handle = archive.extractfile(name)
        if handle is None:
            continue
        with tarfile.open(fileobj=handle, mode="r|*") as inner:
            for member in inner:
                if member.isfile() and member.name == "app/harness.py":
                    return name
    return None


def _read_app_files(archive_path: Path) -> dict:
    """Every ``app/`` file in the image, as bytes."""
    with tarfile.open(archive_path, "r") as archive:
        layer = _project_layer(archive)
        if layer is None:
            return {}
        files = {}
        handle = archive.extractfile(layer)
        with tarfile.open(fileobj=handle, mode="r|*") as inner:
            for member in inner:
                if not member.isfile():
                    continue
                name = member.name
                if not name.startswith("app/"):
                    continue
                stream = inner.extractfile(member)
                if stream is not None:
                    files[name] = stream.read()
        return files


class TestTheShippedImageHoldsTheCurrentCode(unittest.TestCase):
    """The archive and the working tree must agree."""

    def setUp(self):
        self.archives = [ROOT / rel for rel in ARCHIVES]
        self.archives = [p for p in self.archives if p.is_file()]
        if not self.archives:
            self.skipTest("no image archive in the working tree")

    def test_the_archive_carries_the_v10_fixes(self):
        """Every v10 change must be inside the image.

        A missing marker means the image was built from an older tree.
        The archive itself is perfectly well formed - it is simply the
        wrong code, which is why no build-time check caught it.
        """
        for archive_path in self.archives:
            files = _read_app_files(archive_path)
            self.assertTrue(files, "%s has no /app layer" % archive_path)
            for name, marker in V10_MARKERS:
                self.assertIn(name, files,
                              "%s does not carry %s" % (archive_path, name))
                text = files[name].decode("utf-8", "replace")
                self.assertIn(marker, text,
                              "%s: %s does not contain %r - the image was "
                              "built from an older working tree"
                              % (archive_path, name, marker))

    def test_the_image_matches_the_working_tree(self):
        """The image's ``.py`` files must be the repository's ``.py`` files.

        Byte-for-byte.  The platform runs the image, so the image is
        the submission, and the repository is only the explanation of
        it.  When the two disagree, the platform is running code
        nobody can read.
        """
        for archive_path in self.archives:
            files = _read_app_files(archive_path)
            checked = 0
            for name, payload in files.items():
                if not name.endswith(".py"):
                    continue
                relative = name[len("app/"):]
                source = ROOT / relative
                if not source.is_file():
                    self.fail("%s carries %s, which is not in the repository"
                              % (archive_path, relative))
                self.assertEqual(
                    hashlib.sha256(payload).hexdigest(),
                    hashlib.sha256(source.read_bytes()).hexdigest(),
                    "%s: %s differs from the working tree" % (archive_path, relative))
                checked += 1
            self.assertGreater(checked, 10,
                               "%s carries only %d .py file(s)"
                               % (archive_path, checked))

    def test_the_documented_digest_is_the_archives_digest(self):
        """The SHA256 in the documents must be the real one.

        The documents are what the uploader copies the digest from, so
        a stale digest sends the reviewer to the wrong file.
        """
        archive_path = self.archives[0]
        actual = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        sidecar = archive_path.with_suffix(archive_path.suffix + ".sha256")
        if not sidecar.is_file():
            self.skipTest("no digest sidecar")
        recorded = sidecar.read_text(encoding="utf-8").split()[0]
        self.assertEqual(actual, recorded,
                         "%s does not match its own digest sidecar"
                         % sidecar.name)

        for relative in ("docs/作品文档.md",
                         "docs/HARNESS_INTEGRATION_RECORD.md",
                         "docs/百度网盘链接_上传与填写指引.md"):
            path = ROOT / relative
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            if actual not in text:
                self.fail("%s does not carry the archive's real digest %s - "
                          "the reviewer would download the wrong file"
                          % (relative, actual))


if __name__ == "__main__":
    unittest.main()
