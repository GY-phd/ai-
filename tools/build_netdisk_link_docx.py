# -*- coding: utf-8 -*-
"""Write the netdisk-link document that rule 35 asks for.

Rule 35 of the competition's table reads:

    Harness 的系统镜像或者网盘附件（格式为 tar，不大于 50M；超出 50MB
    时，上传网盘链接，格式为 doc 或者 docx）

Our image is **174 MiB**, so it is over the 50 MB limit and the rule
therefore asks for a **netdisk link** in a ``doc``/``docx``.  That file
is the ``harness网盘链接.docx`` in the delivery package.

Why it is generated rather than hand-written
---------------------------------------------
The document has to carry the archive's **size and SHA256**.  Those two
numbers change every time the image is rebuilt - and the image is
rebuilt on every root-cause fix, because the platform runs the image
and the image *is* the submission.  A hand-written document goes stale
the moment the image is rebuilt, and then the reviewer is told to
download a file whose digest does not match the one in the package.

That failure already happened once: the 2026-11-25 rebuild produced an
archive with the *same* SHA256 as the old one, so nothing looked wrong.

So the document is **generated** from the archive itself.  The numbers
cannot drift, because there is nowhere to type them.

Usage::

    python tools/build_netdisk_link_docx.py
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "提交材料_20261125" / "02_Harness系统镜像"
ARCHIVE = PACKAGE / "zhixun-engine-linux-amd64.tar"
OUT = PACKAGE / "harness网盘链接.docx"

# The share the uploader creates on the netdisk.  It is a constant
# because it is the team's own share, not something the archive owns.
LINK = "https://pan.baidu.com/s/1N9R6v4jEiHolmyrCuk3RfA?pwd=1123"
PASSCODE = "1123"


def digest_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(archive: pathlib.Path, out: pathlib.Path) -> str:
    """Write the document and return the digest it carries."""
    hexdigest = digest_of(archive)
    size = archive.stat().st_size
    mib = size / 1048576.0

    try:
        from docx import Document
        from docx.shared import Pt
    except ImportError:  # pragma: no cover - the fallback path
        return _build_without_python_docx(archive, out, hexdigest, size, mib)

    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Consolas"
    style.font.size = Pt(10.5)

    document.add_paragraph("通过网盘分享的文件: zhixun-engine-linux-amd64.tar")
    document.add_paragraph("链接: %s" % LINK)
    document.add_paragraph("提取码: %s" % PASSCODE)
    document.add_paragraph("大小: %d 字节 (%.2f MiB)" % (size, mib))
    document.add_paragraph("SHA256: %s" % hexdigest)
    document.add_paragraph("")
    document.add_paragraph(
        "说明: 本文件是赛题第 35 行「Harness 的系统镜像」超 50 MB 时"
        "提供的网盘附件。镜像归档本身随本包一并提供，"
        "文件名为 zhixun-engine-linux-amd64.tar，"
        "其 SHA256 与上面的值一致，可逐字节核验。")

    out.parent.mkdir(parents=True, exist_ok=True)
    document.save(out)
    return hexdigest


def _build_without_python_docx(archive, out, hexdigest, size, mib):
    """Write the file without ``python-docx``.

    A minimal Word document is a ZIP with a handful of XML parts.  The
    fallback exists so the delivery can be rebuilt on a machine that
    has not installed ``python-docx`` - the document is a hard
    requirement, so "the tool was missing" must not be a valid reason
    for shipping a stale one.
    """
    import zipfile

    lines = [
        "通过网盘分享的文件: zhixun-engine-linux-amd64.tar",
        "链接: %s" % LINK,
        "提取码: %s" % PASSCODE,
        "大小: %d 字节 (%.2f MiB)" % (size, mib),
        "SHA256: %s" % hexdigest,
        "",
        "说明: 本文件是赛题第 35 行「Harness 的系统镜像」超 50 MB 时"
        "提供的网盘附件。镜像归档本身随本包一并提供，"
        "文件名为 zhixun-engine-linux-amd64.tar，"
        "其 SHA256 与上面的值一致，可逐字节核验。",
    ]

    def escape(text):
        return (text.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;"))

    paragraphs = "".join(
        '<w:p><w:r><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" '
        'w:eastAsia="Consolas"/><w:sz w:val="21"/></w:rPr>'
        '<w:t xml:space="preserve">%s</w:t></w:r></w:p>' % escape(line)
        for line in lines)

    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>%s<w:sectPr/></w:body>'
        '</w:document>' % paragraphs)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
        'content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxml'
        'formats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '</Types>')

    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        '</Relationships>')

    document_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>')

    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main">'
        '<w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" '
        'w:eastAsia="Consolas"/><w:sz w:val="21"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults>'
        '</w:styles>')

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive_zip:
        archive_zip.writestr("[Content_Types].xml", content_types)
        archive_zip.writestr("_rels/.rels", rels)
        archive_zip.writestr("word/_rels/document.xml.rels", document_rels)
        archive_zip.writestr("word/document.xml", document)
        archive_zip.writestr("word/styles.xml", styles)
    return hexdigest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    archive = ROOT / "zhixun-engine-linux-amd64-v10.tar"
    if archive.is_file():
        # The package copy is what the rule refers to; make sure the two
        # are the same bytes before the document describes either.
        package_archive = ARCHIVE
        if package_archive.is_file():
            if digest_of(archive) != digest_of(package_archive):
                print("the local build and the package copy differ")
                print("  local  : %s" % archive)
                print("  package: %s" % package_archive)
                return 1
    if not ARCHIVE.is_file():
        print("missing %s" % ARCHIVE)
        return 1

    hexdigest = build(ARCHIVE, OUT)
    print("wrote %s" % OUT)
    print("  %d bytes, carries SHA256 %s"
          % (OUT.stat().st_size, hexdigest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
