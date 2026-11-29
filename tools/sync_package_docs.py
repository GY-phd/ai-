# -*- coding: utf-8 -*-
"""Sync the documents that exist in both ``docs/`` and the package.

A few documents are delivered twice: once under ``docs/`` as the
working copy and once inside ``提交材料_20261125/`` as the delivery
copy.  They were being edited in one place and left stale in the
other, which is how a document ended up quoting two different
baselines for the same measurement.

This copies the working copy over the delivery copy, so the two
cannot disagree.  A document that only exists in one place is not
touched.

Usage::

    python tools/sync_package_docs.py --check
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "提交材料_20261125"

# (source under docs/, destination inside the package)
PAIRS = [
    ("技术报告_正文.md", "09_技术报告与附件/技术报告_正文.md"),
    ("来源声明.md", "09_技术报告与附件/来源声明.md"),
    ("平台规则与评分要点_20261124.md", "09_技术报告与附件/平台规则与评分要点.md"),
    ("平台评测修复说明_v10.md", "09_技术报告与附件/平台评测修复说明_v10.md"),
    ("平台评测修复说明_v11.md", "09_技术报告与附件/平台评测修复说明_v11.md"),
    ("最新技术成果与技术总览.md", "08_技术成果与系统总结/最新技术成果与技术总览.md"),
    ("百度网盘链接_上传与填写指引.md", "02_Harness系统镜像/百度网盘链接_上传与填写指引.md"),
    ("答辩PPT配图索引.md", "07_答辩PPT内容大纲/答辩PPT配图索引.md"),
]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in argv

    drifted = 0
    for source_name, dest_rel in PAIRS:
        source = ROOT / "docs" / source_name
        dest = PKG / dest_rel
        if not source.exists():
            print("missing source: docs/%s" % source_name)
            continue
        if not dest.exists():
            print("missing destination: %s" % dest_rel)
            continue
        if source.read_bytes() == dest.read_bytes():
            continue
        drifted += 1
        if check:
            print("would sync %s" % dest_rel)
        else:
            shutil.copyfile(source, dest)
            print("synced %s" % dest_rel)

    if not drifted:
        print("package documents are in sync")
    return 1 if (check and drifted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
