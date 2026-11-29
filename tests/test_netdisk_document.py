# -*- coding: utf-8 -*-
"""The netdisk-link document must describe the archive that ships.

Rule 35 of the competition's table asks for a netdisk link in a
``doc``/``docx`` when the image is over 50 MB.  Ours is 174 MiB, so
that file is required.

It has to carry the archive's **size and SHA256**, and the image is
rebuilt on every root-cause fix.  A hand-written document therefore
goes stale the moment the image is rebuilt, and then the reviewer is
told to download a file whose digest does not match the package.

That is not a hypothetical.  The 2026-11-25 "v10 rebuild" produced an
archive with the *same* SHA256 as the old one, and every document that
quoted the digest kept quoting the old one without anything failing.

So this test checks the document against the archive itself.
"""
from __future__ import annotations

import hashlib
import re
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "提交材料_20261125" / "02_Harness系统镜像"
ARCHIVE = PACKAGE / "zhixun-engine-linux-amd64.tar"
DOCX = PACKAGE / "harness网盘链接.docx"


def _docx_text(path: Path) -> str:
    """The visible text of a ``.docx``.

    A ``.docx`` is a ZIP of XML parts, so the paragraphs are read out
    of ``word/document.xml`` without needing a Word library.  The
    text of a ``w:t`` element is what a reader sees.
    """
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    paragraphs = re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)
    lines = []
    for paragraph in paragraphs:
        text = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", paragraph, re.S))
        text = (text.replace("&amp;", "&").replace("&lt;", "<")
                .replace("&gt;", ">"))
        if text.strip():
            lines.append(text)
    return "\n".join(lines)


class TestTheNetdiskDocumentDescribesTheShippedArchive(unittest.TestCase):
    """The document and the archive must agree."""

    def setUp(self):
        if not ARCHIVE.is_file() or not DOCX.is_file():
            self.skipTest("the delivery package is not in the working tree")

    def test_the_document_carries_the_archives_real_digest(self):
        actual = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
        text = _docx_text(DOCX)
        self.assertIn(actual, text,
                      "the netdisk document does not carry the archive's "
                      "real digest %s - the reviewer would download the "
                      "wrong file" % actual)

    def test_the_document_carries_the_archives_real_size(self):
        size = ARCHIVE.stat().st_size
        text = _docx_text(DOCX)
        self.assertIn(str(size), text,
                      "the netdisk document does not carry the archive's "
                      "real size %d" % size)

    def test_the_document_carries_the_link_and_the_passcode(self):
        text = _docx_text(DOCX)
        self.assertIn("pan.baidu.com", text)
        self.assertIn("1123", text)
        self.assertIn("zhixun-engine-linux-amd64.tar", text)

    def test_the_document_carries_no_stale_digest(self):
        """No digest other than the real one may appear in it.

        A leftover digest from an older build is exactly the failure
        this document is prone to, so it is checked for explicitly.
        """
        actual = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
        text = _docx_text(DOCX).lower()
        digests = set(re.findall(r"\b[0-9a-f]{64}\b", text))
        self.assertEqual(digests, {actual},
                         "the netdisk document carries digests that are not "
                         "the archive's: %s" % sorted(digests - {actual}))

    def test_the_sidecar_agrees_with_the_archive(self):
        sidecar = ARCHIVE.with_suffix(ARCHIVE.suffix + ".sha256")
        if not sidecar.is_file():
            self.skipTest("no digest sidecar")
        actual = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
        recorded = sidecar.read_text(encoding="utf-8").split()[0]
        self.assertEqual(actual, recorded,
                         "the digest sidecar is stale - it names a file "
                         "that is not the one in the package")


if __name__ == "__main__":
    unittest.main()
