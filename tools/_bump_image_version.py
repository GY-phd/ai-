# -*- coding: utf-8 -*-
"""Point the delivery at the new image build (v13).

The image archive is rebuilt whenever the submission's code changes, and
every document that names the archive has to name the *current* one.  The
replacement is done here, in Python, because the files are UTF-8 and
carry Chinese text - a shell that rewrites them with the wrong encoding
turns the whole document into mojibake.

The version string is the only thing that changes: the file name the
platform's form takes (``zhixun-engine-linux-amd64.tar``) stays the
same, and only the **local** build product carries a version.

Run::

    python tools/_bump_image_version.py 12 13
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: The files that name the local build product.
TARGETS = (
    "tools/write_image_checksum.py",
    "tools/check_submission.py",
    "tools/build_netdisk_link_docx.py",
    "tests/test_image_matches_source.py",
    "docs/平台提交表单填写指南.md",
    "docs/百度网盘链接_上传与填写指引.md",
    "docs/最新技术成果与技术总览.md",
    "docs/平台评测修复说明_v11.md",
    "基岩智序-完整调试过程.md",
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(__doc__)
        return 2
    old, new = argv
    pattern = "zhixun-engine-linux-amd64-v%s.tar" % old
    replacement = "zhixun-engine-linux-amd64-v%s.tar" % new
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
