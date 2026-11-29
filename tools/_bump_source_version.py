# -*- coding: utf-8 -*-
"""Point the delivery at the new source archive (v13).

The same reason as ``tools/_bump_image_version.py``: the files are
UTF-8 and carry Chinese text, so the replacement has to happen in
Python rather than in a shell that rewrites them with the wrong
encoding.

Run::

    python tools/_bump_source_version.py 10 13
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TARGETS = (
    "tools/build_source_archive.py",
    "tools/check_submission_package.py",
    "tools/sync_package_sizes.py",
    "tests/test_source_archive.py",
    "docs/平台提交表单填写指南.md",
    "docs/最新技术成果与技术总览.md",
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(__doc__)
        return 2
    old, new = argv
    pattern = "智训引擎-源码包-v%s.zip" % old
    replacement = "智训引擎-源码包-v%s.zip" % new
    changed = 0
    for relative in TARGETS:
        path = ROOT / relative
        if not path.is_file():
            print("  skip (missing): %s" % relative)
            continue
        text = path.read_text(encoding="utf-8")
        if pattern not in text:
            print("  skip (no match): %s" % relative)
            continue
        path.write_text(text.replace(pattern, replacement), encoding="utf-8")
        print("  updated %s" % relative)
        changed += 1
    print("updated %d file(s)" % changed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
