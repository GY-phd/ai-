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

import hashlib
import re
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
    ("v13优化说明_A_B首轮性能修复_20261129.md",
     "09_技术报告与附件/平台评测修复说明_v13.md"),
    ("最新技术成果与技术总览.md", "08_技术成果与系统总结/最新技术成果与技术总览.md"),
    ("百度网盘链接_上传与填写指引.md", "02_Harness系统镜像/百度网盘链接_上传与填写指引.md"),
    ("答辩PPT配图索引.md", "07_答辩PPT内容大纲/答辩PPT配图索引.md"),
]

# The raw evidence the package carries.  These are copies of files the
# repository holds, so the reviewer has the evidence next to the
# document that cites it - and a copy cannot go stale, because it is
# made from the repository's file.
EVIDENCE = [
    ("runs/harness-offline/experiment_record.json",
     "03_云端实验记录/原始证据/experiment_record.json"),
    ("runs/harness-offline/run_report.json",
     "03_云端实验记录/原始证据/run_report.json"),
    ("runs/harness-offline/ledger.jsonl",
     "03_云端实验记录/原始证据/ledger.jsonl"),
]


#: The package files that quote the image's size and its version tag.
#: The digest is quoted in the README and in the netdisk guide; the
#: size is quoted in the model configuration and in the works
#: document.  They are refreshed together so the package cannot
#: quote a size that does not match the archive it ships.
SIZE_CARRIERS = (
    "README.md",
    "01_模型配置/模型配置.txt",
    "01_模型配置/作品文档.txt",
)


def _refresh_digest_and_size(target: Path, digest: str, size: int, check: bool) -> int:
    """Rewrite the digest and the size a document quotes.

    The digest and the byte count belong to the archive, not to the
    prose, so they are recomputed from the archive itself.  Only
    *full* digests are rewritten: the abbreviated form ("d8b50ba5…")
    is ambiguous - the package also uses eight hex characters for
    platform archive IDs and submission IDs, which must not be
    touched - so those are corrected by hand.
    """
    mib = "%.2f" % (size / 1048576.0)
    grouped = "{:,}".format(size)

    text = target.read_text(encoding="utf-8")
    original = text

    for found in set(re.findall(r"\b[0-9a-f]{64}\b", text)):
        if found != digest:
            text = text.replace(found, digest)
    text = re.sub(r"\b18[0-9](?:,[0-9]{3}){2}\b", grouped, text)
    text = re.sub(r"\b\d+\.\d{2} MiB\b", "%s MiB" % mib, text)

    if text == original:
        return 0
    if check:
        print("would refresh %s (digest and size)" % target.relative_to(PKG))
    else:
        target.write_text(text, encoding="utf-8")
        print("refreshed %s (digest and size)" % target.relative_to(PKG))
    return 1


def _refresh_readme(readme: Path, check: bool) -> int:
    """Refresh the README from the shipped archive.

    The README states the image's SHA256 in three places and its size
    in several more.  Those numbers are recomputed from the archive
    itself rather than edited by hand - a README that quotes a stale
    digest is worse than no README.
    """
    archive = PKG / "02_Harness系统镜像" / "zhixun-engine-linux-amd64.tar"
    if not archive.exists():
        return 0

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    size = archive.stat().st_size
    return _refresh_digest_and_size(readme, digest, size, check)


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

    # The package README quotes the image digest and size in several
    # places.  It is generated from the shipped archive, so it is
    # refreshed here rather than edited by hand - a README that quotes
    # a stale digest is worse than no README.
    readme = PKG / "README.md"
    if readme.exists():
        drifted += _refresh_readme(readme, check)

    # The model configuration and the works document quote the image's
    # size too; they must not drift away from the archive either.
    archive = PKG / "02_Harness系统镜像" / "zhixun-engine-linux-amd64.tar"
    if archive.exists():
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        size = archive.stat().st_size
        for relative in SIZE_CARRIERS:
            carrier = PKG / relative
            if not carrier.exists():
                continue
            drifted += _refresh_digest_and_size(carrier, digest, size, check)

    for source_rel, dest_rel in EVIDENCE:
        source = ROOT / source_rel
        dest = PKG / dest_rel
        if not source.exists():
            print("missing evidence: %s" % source_rel)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() == source.read_bytes():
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
