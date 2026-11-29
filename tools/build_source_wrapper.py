# -*- coding: utf-8 -*-
"""Rebuild the wrapper archive ``06_源码与依赖/源码.zip``.

The package carries **two** source archives and they must not disagree:

``智训引擎-源码包-v13.zip``
    the full source, built by ``tools/build_source_archive.py``;
``源码.zip``
    a small wrapper that holds the top-level files a reviewer opens
    first (the Dockerfile, the licence, the requirements and the full
    archive itself).

The wrapper used to hold the **old** archive inside it, so a reviewer
who unzipped ``源码.zip`` got the previous version's code while the
package's own manifest pointed at the new one.  This rebuilds the
wrapper around whatever the current archive is called.

Run::

    python tools/build_source_wrapper.py
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "提交材料_20261125" / "06_源码与依赖"
WRAPPER = PACKAGE / "源码.zip"

#: The files the wrapper carries besides the source archive itself.
WRAPPER_FILES = (
    "Dockerfile",
    "LICENSE",
    "MANIFEST.json",
    "requirements.txt",
    "requirements-dev.txt",
)


def current_archive():
    """The newest source archive in the package."""
    candidates = sorted(PACKAGE.glob("智训引擎-源码包-v*.zip"))
    if not candidates:
        raise SystemExit("no source archive in %s" % PACKAGE)
    return candidates[-1]


def main():
    source = current_archive()
    if WRAPPER.exists():
        WRAPPER.unlink()

    members = []
    for name in WRAPPER_FILES:
        path = PACKAGE / name
        if path.is_file():
            members.append((path, name))
        else:
            print("  skip (missing): %s" % name)
    members.append((source, source.name))

    with zipfile.ZipFile(WRAPPER, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for path, name in members:
            data = path.read_bytes()
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.file_size = len(data)
            archive.writestr(info, data)

    size = WRAPPER.stat().st_size
    print("wrote %s" % WRAPPER)
    print("  wraps %s" % source.name)
    print("  files: %d" % len(members))
    print("  size : %d bytes (%.2f MB)" % (size, size / 1048576.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
