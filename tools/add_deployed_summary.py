# -*- coding: utf-8 -*-
"""Add the deployed-model summary to an existing offline run report.

The report's last round is not necessarily the model the platform
scores: a candidate the guard rejected leaves the parent in place, so
the final round's ``validation_after`` describes a model that was never
submitted.  A reviewer reading the training-record URL would take that
number for the score.

This recomputes the ``deployed`` block with the same function the
rehearsal itself uses and writes it into the report, so the file that
the platform form points at says what was actually deployed.  The round
data is not touched.

Usage::

    python tools/add_deployed_summary.py runs/harness-offline/run_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.run_harness_offline import _deployed_summary  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    target = Path(argv[0]) if argv else ROOT / "runs" / "harness-offline" / "run_report.json"
    if not target.is_absolute():
        target = ROOT / target
    if not target.exists():
        print("missing report: %s" % target, file=sys.stderr)
        return 1

    report = json.loads(target.read_text(encoding="utf-8"))
    for key, block in report.get("datasets", {}).items():
        block["deployed"] = _deployed_summary(key, block.get("rounds") or [])
        d = block["deployed"]
        print("%s deployed %s = %s (baseline %s, %d/%d rounds adopted)"
              % (key, d["metric"], d["deployed"], d["baseline"],
                 d["adopted_rounds"], d["total_rounds"]))

    target.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                 indent=2) + "\n", encoding="utf-8")
    print("wrote %s" % target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
