# -*- coding: utf-8 -*-
"""Write the current image digest into the documents that quote it.

Several documents quote the shipped image's SHA256 and its size.  When
the image is rebuilt those quotes become **lies** - a reviewer who
downloads the archive and checks the digest finds a mismatch, and the
only thing the mismatch says is that the document was not updated.

This rewrites the digest and the size in place, in the documents that
carry them, and it refuses to touch a document that does not mention
them - a blind replace would put a digest into a file that has no
business quoting one.

Run::

    python tools/sync_image_digest.py
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "提交材料_20261125" / "02_Harness系统镜像"
ARCHIVE = PACKAGE / "zhixun-engine-linux-amd64.tar"

#: The documents that quote the digest and/or the size.
DOCUMENTS = (
    "docs/百度网盘链接_上传与填写指引.md",
    "docs/最新技术成果与技术总览.md",
    "docs/平台提交表单填写指南.md",
    "docs/HARNESS_INTEGRATION_RECORD.md",
    "docs/作品文档.md",
)

#: A digest, as it appears in the documents.
DIGEST_PATTERN = re.compile(r"\b[0-9a-f]{64}\b")
#: A byte count, as it appears in the documents.
SIZE_PATTERN = re.compile(r"\b18[0-9]{7}\b")
#: The same count, written with thousands separators.
SIZE_GROUPED_PATTERN = re.compile(r"\b18[0-9](?:,[0-9]{3}){2}\b")


def format_size(size: int) -> str:
    """``182732800`` -> ``182,732,800``."""
    return "{:,}".format(size)


def format_mib(size: int) -> str:
    """``182732800`` -> ``174.31``."""
    return "%.2f" % (size / (1024.0 * 1024.0))


def digest_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    if not ARCHIVE.is_file():
        print("missing %s" % ARCHIVE)
        return 1
    hexdigest = digest_of(ARCHIVE)
    size = ARCHIVE.stat().st_size
    print("the shipped archive: %d bytes, SHA256 %s" % (size, hexdigest))

    # The digests the documents used to quote, so they can be replaced
    # with the current one.  They are the digests of *previous* builds.
    stale = set()
    for relative in DOCUMENTS:
        path = ROOT / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for found in DIGEST_PATTERN.findall(text):
            if found != hexdigest:
                stale.add(found)

    changed = 0
    for relative in DOCUMENTS:
        path = ROOT / relative
        if not path.is_file():
            print("  skip (missing): %s" % relative)
            continue
        text = path.read_text(encoding="utf-8")
        original = text
        for old in stale:
            text = text.replace(old, hexdigest)
        text = SIZE_PATTERN.sub(str(size), text)
        text = SIZE_GROUPED_PATTERN.sub(format_size(size), text)
        text = re.sub(r"\b\d+\.\d{2} MiB\b", "%s MiB" % format_mib(size), text)
        if text == original:
            continue
        path.write_text(text, encoding="utf-8")
        print("  updated %s" % relative)
        changed += 1
    print("updated %d document(s)" % changed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
