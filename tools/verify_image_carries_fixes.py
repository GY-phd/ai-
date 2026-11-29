# -*- coding: utf-8 -*-
"""Check that the shipped image really carries the A/B fixes.

The v10 build shipped an archive whose SHA256 was identical to the
v8 archive: the build had succeeded, the archive was a well-formed
docker archive, and the layer simply did not hold the new code.  Every
signature check passed and the platform still evaluated the old code.

This script reads the code **out of the layer** and asks the question
that actually matters: are the fixes in there?

Run::

    python tools/verify_image_carries_fixes.py
"""
from __future__ import annotations

import hashlib
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "zhixun-engine-linux-amd64-v13.tar"

#: The markers of the A/B fixes.  Each entry is
#: (path inside the layer, the text that must be present).
MARKERS = (
    ("app/contest_baselines/adapters/profile_a.py", "SCALE_SWAMPING_SIGNAL"),
    ("app/contest_baselines/adapters/profile_a.py", "the-scale-is-swamping-the-signal"),
    ("app/contest_baselines/adapters/profile_a.py", "return -3"),
    ("app/contest_baselines/adapters/profile_a.py", "return 16"),
    ("app/contest_baselines/adapters/profile_b.py", "return 7"),
    ("app/contest_baselines/adapters/profile_b.py", "the-parent-was-left-unconverged"),
    ("app/contest_baselines/adapters/profile_b.py", "UNCONVERGED"),
    ("app/contest_baselines/strategies.py", "_epoch_step"),
    ("app/contest_baselines/model.py", "def calibrate"),
    ("app/contest_baselines/layers/controller/round.py", "_apply_calibration"),
)


def read_from_layer(archive: Path, wanted: str):
    """Return the bytes of ``wanted`` from the application's layer."""
    with tarfile.open(archive) as outer:
        for member in outer.getmembers():
            if not member.name.endswith("/layer.tar"):
                continue
            handle = outer.extractfile(member)
            if handle is None:
                continue
            with tarfile.open(fileobj=handle) as layer:
                for inner in layer.getmembers():
                    if inner.name == wanted:
                        payload = layer.extractfile(inner)
                        if payload is None:
                            continue
                        return payload.read()
    return None


def main():
    if not ARCHIVE.is_file():
        print("missing %s" % ARCHIVE)
        return 1

    failures = 0
    for relative, marker in MARKERS:
        payload = read_from_layer(ARCHIVE, relative)
        if payload is None:
            print("  MISSING FILE  %s" % relative)
            failures += 1
            continue
        text = payload.decode("utf-8", errors="replace")
        if marker not in text:
            print("  MISSING MARKER %s :: %r" % (relative, marker))
            failures += 1
        else:
            print("  ok  %-52s %r" % (relative, marker))

    # The shipped archive and the copy inside the package must be the
    # same bytes; a stale copy in the package is just as fatal as a
    # stale image.
    package_copy = (
        ROOT / "提交材料_20261125" / "02_Harness系统镜像" / "zhixun-engine-linux-amd64.tar"
    )
    if package_copy.is_file():
        digest_a = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
        digest_b = hashlib.sha256(package_copy.read_bytes()).hexdigest()
        if digest_a != digest_b:
            print("  MISMATCH  the package copy differs from the root archive")
            failures += 1
        else:
            print("  ok  the package copy is byte-identical (%s)" % digest_a[:12])

    if failures:
        print("%d check(s) FAILED" % failures)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
