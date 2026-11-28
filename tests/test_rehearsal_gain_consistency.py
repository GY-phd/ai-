# -*- coding: utf-8 -*-
"""The offline rehearsal's gains must be measured against its own baseline.

The A direction exposed this.  The rehearsal measures on the public
validation split and its round-1 parent reads **0.7140** there, but
the documents quoted **0.7240** - the official static baseline, read by
a different harness - and then subtracted it from the rehearsal's
validation number.  The two are on the same rows but not the same
checkpoint, so the gain was stated as **+2.35 %** when the
same-quantity comparison is **+3.78 %**.

A reviewer who checks the arithmetic against
``runs/harness-offline/run_report.json`` would find the mismatch, and
an inflated or deflated gain is exactly the kind of thing that costs
expert points.  So the documents are checked against the report.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "runs" / "harness-offline" / "run_report.json"

DOCS = [
    "docs/项目说明书_正文.md",
    "docs/技术报告_正文.md",
    "docs/答辩PPT内容大纲.md",
    "docs/最新技术成果与技术总览.md",
]


def _deployed():
    if not REPORT.exists():
        return {}
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    return {k: v.get("deployed") or {} for k, v in report.get("datasets", {}).items()}


class TestRehearsalGainsAreSelfConsistent:
    def test_the_report_carries_a_deployed_block(self):
        deployed = _deployed()
        assert deployed, "run_report.json 没有 deployed 块"
        for key in ("A", "B", "C"):
            block = deployed[key]
            assert block.get("baseline") is not None, key
            assert block.get("deployed") is not None, key
            assert block.get("relative_gain") is not None, key

    def test_the_relative_gain_matches_its_own_two_numbers(self):
        for key, block in _deployed().items():
            baseline = block["baseline"]
            final = block["deployed"]
            gain = block["relative_gain"]
            if block["metric"] == "macro_f1":
                expected = (final - baseline) / baseline
            else:
                expected = (baseline - final) / baseline
            assert abs(gain - expected) < 1e-6, (
                "%s 的 relative_gain 与它自己的两个数对不上" % key)

    def test_no_document_quotes_the_old_mixed_scale_gain(self):
        # +2.35 % came from subtracting 0.7240 from the rehearsal's
        # validation number.  Nothing may quote it any more.
        for relative in DOCS:
            path = ROOT / relative
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            assert "2.35%" not in text, relative

    def test_the_a_row_pairs_the_rehearsal_baseline_with_its_gain(self):
        deployed = _deployed()
        if not deployed:
            return
        a = deployed["A"]
        baseline = "%.4f" % a["baseline"]
        gain = "%+.2f%%" % (a["relative_gain"] * 100.0)
        for relative in DOCS:
            path = ROOT / relative
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            for line in text.split("\n"):
                if "Macro-F1" not in line or "0.7410" not in line:
                    continue
                if "|" not in line:
                    continue
                assert baseline in line, (
                    "%s 里的 A 行没有用演练自己的基线 %s: %s"
                    % (relative, baseline, line))
                assert gain in line, (
                    "%s 里的 A 行没有用演练自己的增益 %s: %s"
                    % (relative, gain, line))

    def test_the_package_copy_of_the_documents_agrees_with_the_source(self):
        pairs = [
            ("docs/技术报告_正文.md", "09_技术报告与附件/技术报告_正文.md"),
            ("docs/来源声明.md", "09_技术报告与附件/来源声明.md"),
            ("docs/平台评测修复说明_v10.md", "09_技术报告与附件/平台评测修复说明_v10.md"),
        ]
        for source_rel, dest_rel in pairs:
            source = ROOT / source_rel
            dest = ROOT / "提交材料_20261125" / dest_rel
            if not source.exists() or not dest.exists():
                continue
            assert source.read_bytes() == dest.read_bytes(), (
                "%s 与交付副本不一致" % source_rel)
