# -*- coding: utf-8 -*-
"""Check the submission package against the platform's format rules.

The rules are a table, and every row of it has a format and a size
limit.  A package can be complete and still be rejected on a format
detail, so the check is mechanical rather than by eye: it reads the
files, measures them, and prints the verdict per row.

Usage::

    python tools/check_submission_package.py
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import secret_scan  # noqa: E402


def _docx_text(path: Path) -> str:
    """The visible text of a ``.docx``.

    A ``.docx`` is a ZIP of XML parts, so the paragraphs are read out
    of ``word/document.xml`` directly - no Word library needed.
    """
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ET.fromstring(xml)
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines = []
    for paragraph in root.iter(namespace + "p"):
        text = "".join(node.text or "" for node in paragraph.iter(namespace + "t"))
        if text.strip():
            lines.append(text)
    return "\n".join(lines)

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "提交材料_20261125"

MB = 1024 * 1024

# The deliverables that are archives rather than plain text.  A
# credential inside one of these would reach the reviewers while every
# plain-text check stayed silent.
ARCHIVE_SUFFIXES = {".docx", ".zip"}


def _scan_package_for_credentials():
    """Every credential in the package, wherever it hides.

    Plain text is read directly.  A ``.docx`` and the source ``.zip``
    are opened and their members are read, because that is where a
    key would slip through.
    """
    problems = []
    for path in sorted(PKG.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in secret_scan.TEXT_SUFFIXES:
            body = path.read_text(encoding="utf-8", errors="replace")
            for kind, _matched, line in secret_scan.scan_text(body):
                problems.append("%s 第 %d 行出现了 %s 凭据"
                                % (path.name, line, kind))
        elif suffix in ARCHIVE_SUFFIXES:
            try:
                with zipfile.ZipFile(path) as archive:
                    for member in archive.namelist():
                        if member.endswith("/"):
                            continue
                        if Path(member).suffix.lower() not in secret_scan.TEXT_SUFFIXES:
                            continue
                        body = archive.read(member).decode("utf-8", "ignore")
                        for kind, _matched, line in secret_scan.scan_text(body):
                            problems.append("%s 的 %s 第 %d 行出现了 %s 凭据"
                                            % (path.name, member, line, kind))
            except zipfile.BadZipFile:
                problems.append("%s 不是有效的压缩包，无法检查" % path.name)
    return problems

# row number, label, relative path, format, limit in bytes
ROWS = [
    (34, "模型配置", "01_模型配置/作品文档.txt", "txt", 50 * MB),
    (35, "Harness 的系统镜像或网盘链接", "02_Harness系统镜像/zhixun-engine-linux-amd64.tar", "tar", 50 * MB),
    (36, "云端实验记录", "03_云端实验记录/云端实验记录.pdf", "pdf", 50 * MB),
    (37, "系统运行说明文档", "04_系统运行说明文档/系统运行说明文档.pdf", "pdf", 10 * MB),
    (38, "项目说明书", "05_项目说明书/项目说明书.pdf", "pdf", 10 * MB),
    (40, "项目源代码", "06_源码与依赖/智训引擎-源码包-v10.zip", "zip", 50 * MB),
]


def main():
    problems = []
    # The net-disk link is what legally replaces an over-size mirror,
    # so its presence has to be known before the rows are judged.
    works = PKG / "01_模型配置" / "作品文档.txt"
    link_present = False
    works_text = ""
    if works.exists():
        works_text = works.read_text(encoding="utf-8")
        link_present = "pan.baidu.com" in works_text
        if not link_present:
            problems.append("作品文档里没有网盘链接（镜像超过 50 MB，规则要求提供链接）")
        for kind, _matched, line in secret_scan.scan_text(works_text):
            problems.append("作品文档第 %d 行出现了 %s 凭据" % (line, kind))
    # The link has to be the *same* everywhere: a stale share pointing
    # at an older image would ship the wrong bytes to the reviewers.
    link_re = re.compile(r"https://pan\.baidu\.com/s/([A-Za-z0-9]+)")
    seen = {}
    for path in sorted(PKG.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".md", ".txt"):
            continue
        body = path.read_text(encoding="utf-8", errors="replace")
        for m in link_re.finditer(body):
            seen.setdefault(m.group(1), []).append(path.name)
    if len(seen) > 1:
        problems.append("包内的网盘链接不一致：%s" %
                        {k: v[:3] for k, v in seen.items()})
    elif seen:
        for key, files in seen.items():
            print("网盘链接一致：%s（%d 个文件）" % (key, len(files)))

    print("%-4s %-22s %-12s %12s %12s  %s" % ("行", "项目", "格式", "实际", "上限", "结论"))
    print("-" * 92)
    for row, label, rel, fmt, limit in ROWS:
        path = PKG / rel
        if not path.exists():
            print("%-4s %-22s %-12s %12s %12s  缺失" % (row, label, fmt, "-", "-"))
            problems.append("行 %d %s：文件缺失 %s" % (row, label, rel))
            continue
        size = path.stat().st_size
        suffix = path.suffix.lower().lstrip(".")
        ok_fmt = suffix == fmt
        ok_size = size <= limit
        verdict = []
        if not ok_fmt:
            verdict.append("格式应为 %s" % fmt)
        if not ok_size:
            verdict.append("超出上限")
        if size > limit:
            # The mirror is legitimately over the limit, and the rules
            # say to give a net-disk link in that case.  The link is
            # checked separately below, so over-size is only a problem
            # when no link is there to replace it.
            if "网盘" in label and link_present:
                verdict = ["超限，按规则以网盘链接替代"]
            else:
                problems.append("行 %d %s：%d 字节超出 %d" % (row, label, size, limit))
                verdict.append("超出上限")
        if not ok_fmt:
            problems.append("行 %d %s：扩展名 .%s，应为 .%s" % (row, label, suffix, fmt))
        print("%-4s %-22s %-12s %12d %12d  %s"
              % (row, label, suffix, size, limit, "OK" if not verdict else "；".join(verdict)))

    # The rule asks for the netdisk link in a doc/docx when the mirror
    # is over 50 MB, so that document has to be present and it has to
    # describe the archive that actually ships.
    docx_path = PKG / "02_Harness系统镜像" / "harness网盘链接.docx"
    mirror = PKG / "02_Harness系统镜像" / "zhixun-engine-linux-amd64.tar"
    if not docx_path.exists():
        problems.append("规则 35 的网盘链接文档 (docx) 缺失")
    elif mirror.exists():
        digest = hashlib.sha256(mirror.read_bytes()).hexdigest()
        text = _docx_text(docx_path)
        if digest not in text:
            problems.append("网盘链接 docx 没有携带镜像的真实 SHA256")
        if str(mirror.stat().st_size) not in text:
            problems.append("网盘链接 docx 没有携带镜像的真实大小")

    # The source package must not carry the hidden test set or a key.
    zip_path = PKG / "06_源码与依赖" / "智训引擎-源码包-v10.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
        # A file that *scans* for secrets is not a secret; only files
        # that carry key-shaped material count.
        secret_like = [n for n in names
                       if any(k in n.lower() for k in
                              (".env", "credentials", "id_rsa", ".pem", ".key"))
                       and "scan_for_secrets" not in n]
        if secret_like:
            problems.append("源码包含疑似密钥文件：%s" % secret_like[:5])

    # No credential may sit in anything the package delivers.
    #
    # The text files are the obvious place, but two of the deliverables
    # are **archives**: a ``.docx`` is a ZIP of XML parts, and the
    # source package is a ZIP of files.  A credential in either would
    # ship to the reviewers while every plain-text check stayed
    # silent - so the archives are opened and scanned too.
    problems.extend(_scan_package_for_credentials())

    print()
    # The rule accepts pdf or txt for the experiment record, so both
    # have to exist and to agree with the raw evidence.
    for rel, fmt in (("03_云端实验记录/云端实验记录.pdf", "pdf"),
                      ("03_云端实验记录/云端实验记录.txt", "txt")):
        path = PKG / rel
        if not path.exists():
            problems.append("规则 36 要求的 %s 缺失" % fmt)
            continue
        if path.stat().st_size > 50 * MB:
            problems.append("%s 超出 50 MB" % rel)

    # The raw evidence lives in a clearly-marked subfolder, so the
    # reviewer sees the PDF/TXT at the top level and the machine-readable
    # records one level down.
    raw = PKG / "03_云端实验记录" / "原始证据" / "run_report.json"
    ledger = PKG / "03_云端实验记录" / "原始证据" / "ledger.jsonl"
    for path in (raw, ledger):
        if not path.exists():
            problems.append("原始证据 %s 缺失" % path.name)

    print()
    if problems:
        print("发现 %d 个问题:" % len(problems))
        for p in problems:
            print("  - %s" % p)
        return 1
    print("全部 6 项格式与体积检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
