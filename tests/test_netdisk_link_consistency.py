# -*- coding: utf-8 -*-
"""The net-disk link must be the same everywhere in the package.

The mirror is over the 50 MB limit, so the rules let a net-disk link
replace it.  That link is the only route by which a reviewer can get
the image, and the image is what the whole submission is judged on.

A stale share is the quiet failure mode here: the package keeps its
own copy of the tar, so nothing breaks locally, and the reviewer
simply downloads an older image that lacks the two root-cause fixes.
The check is therefore on *consistency* across the package rather than
on the presence of a link.
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import secret_scan  # noqa: E402

PKG = ROOT / "提交材料_20261125"

LINK_RE = re.compile(r"https://pan\.baidu\.com/s/([A-Za-z0-9]+)")


def _text_files():
    for path in sorted(PKG.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        yield path


def _docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    return re.sub(r"<[^>]+>", "", xml)


class TestTheCredentialSweepActuallyFires:
    """A sweep that never fires proves nothing.

    The sweep is planted with a credential in each of the three places
    one can hide - a plain text file, the XML inside a ``.docx``, and
    a member of the source ``.zip`` - and it has to find all three.
    Without this, a sweep that silently stopped working would look
    exactly like a clean package.
    """

    def _scan(self, folder):
        import check_submission_package as checker
        original = checker.PKG
        checker.PKG = folder
        try:
            return checker._scan_package_for_credentials()
        finally:
            checker.PKG = original

    def test_it_finds_a_credential_in_each_hiding_place(self):
        import tempfile

        key = "trio_" + "38GR1Gr5mKZOnP5wr2ETxxZuiSYwhOIsErZMy"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "pkg"
            folder.mkdir()

            (folder / "a.txt").write_text("k = %s\n" % key, encoding="utf-8")

            with zipfile.ZipFile(folder / "b.docx", "w") as archive:
                archive.writestr("word/document.xml",
                                 "<p>%s</p>" % key)

            with zipfile.ZipFile(folder / "c.zip", "w") as archive:
                archive.writestr("x.py", "k = %s\n" % key)

            found = self._scan(folder)
            assert len(found) == 3, found
            assert any("a.txt" in item for item in found), found
            assert any("b.docx" in item for item in found), found
            assert any("c.zip" in item for item in found), found


class TestNetDiskLinkIsConsistent:
    def test_every_document_that_names_a_link_names_the_same_one(self):
        found = {}
        for path in _text_files():
            body = path.read_text(encoding="utf-8", errors="replace")
            for m in LINK_RE.finditer(body):
                found.setdefault(m.group(1), []).append(path.name)
        assert found, "没有任何文档给出网盘链接"
        assert len(found) == 1, (
            "网盘链接不一致，评审会下载到旧镜像: %s" % found)

    def test_the_docx_upload_carries_the_same_link(self):
        docx = PKG / "02_Harness系统镜像" / "harness网盘链接.docx"
        assert docx.exists(), "缺少镜像上传位要用的 docx"
        found = LINK_RE.findall(_docx_text(docx))
        assert found, "docx 里没有网盘链接"

        text_links = set()
        for path in _text_files():
            body = path.read_text(encoding="utf-8", errors="replace")
            text_links.update(LINK_RE.findall(body))
        assert set(found) & text_links, (
            "docx 的链接 %s 与文档里的 %s 不是同一个" % (found, text_links))

    def test_the_works_document_has_the_link(self):
        works = PKG / "01_模型配置" / "作品文档.txt"
        assert works.exists()
        body = works.read_text(encoding="utf-8")
        assert LINK_RE.search(body), "作品文档里没有网盘链接"

    def test_no_api_key_leaked_into_the_package(self):
        """No credential in the delivery package.

        The check is by **shape**, not by a list of known keys: a
        rotated key has to be caught the day it is written.

        It covers the **archives** too.  A ``.docx`` is a ZIP of XML
        parts and the source package is a ZIP of files, so a key
        inside either would ship to the reviewers while every
        plain-text check stayed silent.
        """
        import zipfile

        for path in _text_files():
            body = path.read_text(encoding="utf-8", errors="replace")
            for kind, _matched, line in secret_scan.scan_text(body):
                raise AssertionError("%s carries a %s secret at line %d"
                                     % (path.name, kind, line))

        for path in sorted(PKG.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (".docx", ".zip"):
                continue
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    if member.endswith("/"):
                        continue
                    if Path(member).suffix.lower() not in secret_scan.TEXT_SUFFIXES:
                        continue
                    body = archive.read(member).decode("utf-8", "ignore")
                    for kind, _matched, line in secret_scan.scan_text(body):
                        raise AssertionError(
                            "%s holds %s, which carries a %s secret "
                            "at line %d" % (path.name, member, kind, line))
