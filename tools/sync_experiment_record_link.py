# -*- coding: utf-8 -*-
"""Point every "training record link" reference at the merged record.

The platform's form has one field for the cloud experiment record, and
the evidence for this project lives in three places: the rehearsal, the
decision-layer fine-tuning, and the root-cause research.

``tools/build_merged_experiment_record.py`` merges them into
``runs/harness-offline/experiment_record.json``.  This tool writes that
one link into every document that quotes a training-record link, so the
form, the works document and the runbook cannot disagree about which
URL the reviewer is sent to.

Usage::

    python tools/sync_experiment_record_link.py
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

MERGED_PATH = "runs/harness-offline/experiment_record.json"
MERGED_URL = ("https://raw.githubusercontent.com/GY-phd/ai-/main/"
              + MERGED_PATH)

# The documents that quote a training-record link.
TARGETS = [
    ROOT / "docs" / "作品文档.md",
    ROOT / "docs" / "平台提交表单填写指南.md",
    ROOT / "docs" / "系统运行说明文档_正文.md",
    ROOT / "docs" / "HARNESS_INTEGRATION_RECORD.md",
    ROOT / "docs" / "最新技术成果与技术总览.md",
    ROOT / "docs" / "项目说明书_正文.md",
    ROOT / "docs" / "技术报告_正文.md",
    ROOT / "docs" / "训练凭证.md",
    ROOT / "README.md",
]

# The old link.  It is replaced only where it is *the* link the form
# takes - a document that merely mentions the report file by name keeps
# saying so, because the file still exists and is still evidence.
OLD_URL = ("https://raw.githubusercontent.com/GY-phd/ai-/main/"
           "runs/harness-offline/run_report.json")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    check_only = "--check" in argv

    changed = []
    problems = []
    for path in TARGETS:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if OLD_URL not in text:
            continue
        new_text = text.replace(OLD_URL, MERGED_URL)
        if new_text == text:
            continue
        if check_only:
            problems.append(path.relative_to(ROOT).as_posix())
            continue
        path.write_text(new_text, encoding="utf-8")
        changed.append(path.relative_to(ROOT).as_posix())

    if check_only:
        if problems:
            print("these documents still point at the un-merged link:")
            for name in problems:
                print("  %s" % name)
            return 1
        print("every document points at %s" % MERGED_URL)
        return 0

    for name in changed:
        print("updated %s" % name)
    if not changed:
        print("every document already points at %s" % MERGED_URL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
