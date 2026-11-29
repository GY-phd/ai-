# -*- coding: utf-8 -*-
"""Write the image's sha256 sidecar with the **submitted** file name.

The build tool writes the sidecar next to the archive it just produced,
and that archive carries the version in its name.  The submission
package ships the archive under the plain name the platform expects
(``zhixun-engine-linux-amd64.tar``), so the sidecar has to name **that**
file or a reviewer running ``sha256sum -c`` gets a "file not found".

It also writes the sidecar next to the **local build product**, so
both copies of the archive are self-describing.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "提交材料_20261125" / "02_Harness系统镜像"
LOCAL = ROOT / "zhixun-engine-linux-amd64-v13.tar"

# (the archive, the name the sidecar must refer to)
TARGETS = [
    (PACKAGE / "zhixun-engine-linux-amd64.tar", "zhixun-engine-linux-amd64.tar"),
    (LOCAL, "zhixun-engine-linux-amd64-v13.tar"),
]


def digest_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    written = 0
    for archive, name in TARGETS:
        if not archive.is_file():
            print("missing %s" % archive)
            continue
        hexdigest = digest_of(archive)
        sidecar = archive.with_suffix(archive.suffix + ".sha256")
        sidecar.write_text("%s  %s\n" % (hexdigest, name), encoding="utf-8")
        print("wrote %s" % sidecar)
        print("  %s  %s (%d bytes)"
              % (hexdigest, name, archive.stat().st_size))
        written += 1
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
