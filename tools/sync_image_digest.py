# -*- coding: utf-8 -*-
"""Write the image's SHA256 into every document that quotes it.

The archive's digest is quoted in several places: the works document,
the runbook, the netdisk guide, the integration record, the package
README.  Each of them used to carry a hand-typed literal, and a literal
goes stale the moment the image is rebuilt.

The image is rebuilt on every root-cause fix, because the platform runs
the image and the image *is* the submission.  So the literals were
guaranteed to go stale, and nothing failed when they did.

This tool rewrites every quoted digest from the archive itself.  The
documents are the only things that carry the value, and they are all
**outside** the image - so the update is one-way and settles.

Usage::

    python tools/sync_image_digest.py
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "提交材料_20261125"
ARCHIVE = PACKAGE / "02_Harness系统镜像" / "zhixun-engine-linux-amd64.tar"

# Every file that quotes the digest.  A file that does not quote it is
# simply left alone.
TARGETS = [
    ROOT / "docs" / "作品文档.md",
    ROOT / "docs" / "HARNESS_INTEGRATION_RECORD.md",
    ROOT / "docs" / "系统运行说明文档_正文.md",
    ROOT / "docs" / "平台提交表单填写指南.md",
    ROOT / "docs" / "最新技术成果与技术总览.md",
    ROOT / "docs" / "百度网盘链接_上传与填写指引.md",
    ROOT / "基岩智序-完整调试过程.md",
    ROOT / "提交材料_20261125" / "README.md",
]

# A 64-character hex run.  The digest is the only thing of that shape
# in these documents.
DIGEST = re.compile(r"\b[0-9a-f]{64}\b")

# The digests that are known to be *historical* - the ones that describe
# an archive the platform already received, or an earlier build.  Those
# must not be rewritten: rewriting them would make the history lie.
#
# A digest is historical when the text around it says so.  The check is
# deliberately conservative: a digest next to the word "旧" (old) or
# "作废" (void) or "历史" (history) is history.
HISTORY_MARKERS = ("旧包", "旧镜像", "作废", "历史", "此前接收", "旧分享",
                    "上一次", "2026-11-25 那次", "v8 旧")


def digest_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_historical(line: str) -> bool:
    return any(marker in line for marker in HISTORY_MARKERS)


def main(argv=None):
    if not ARCHIVE.is_file():
        print("missing %s" % ARCHIVE)
        return 1
    actual = digest_of(ARCHIVE)

    changed = []
    for path in TARGETS:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.split("\n")
        touched = False
        for index, line in enumerate(lines):
            if actual in line:
                continue
            digests = DIGEST.findall(line)
            if not digests:
                continue
            if _is_historical(line):
                continue
            new_line = DIGEST.sub(actual, line)
            if new_line != line:
                lines[index] = new_line
                touched = True
        if touched:
            path.write_text("\n".join(lines), encoding="utf-8")
            changed.append(path.relative_to(ROOT).as_posix())

    for name in changed:
        print("updated %s" % name)
    if not changed:
        print("every document already quotes %s" % actual)
    else:
        print("the archive's digest is %s" % actual)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
