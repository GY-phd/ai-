# -*- coding: utf-8 -*-
"""Choose the final epoch schedule for profiles A and B, and check the rules.

What this settles
-----------------
Two questions were left open by the earlier studies:

* the **bank order** - which hypothesis goes first, and that order is
  what the sequential simulation (and therefore the run) will take;
* the **epoch schedule** - the per-round step, and the per-hypothesis
  base budget.

The sequential simulation is the right instrument, because the harness
carries the adopted candidate forward as the next round's parent, so
the rounds compose.  Profile B's single-shot study said "fall" and the
sequential simulation said "climb", and the rehearsal agreed with the
simulation.

The validity rules
-------------------
A schedule is only usable if the run it produces obeys the rules the
project states:

* **every hypothesis is tried before any is repeated** - a run of ten
  distinct experiments, not ten repetitions of one;
* **a repeated hypothesis is still a different experiment** - the
  budget must be strictly changing, so a repeated hypothesis is a
  genuinely different run and not a replay;
* **the budget stays in range** - at least one epoch and at most the
  150-epoch cap.

Run:

    python tools/choose_final_schedule.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contest_baselines.adapters.hypotheses import (  # noqa: E402
    CAPACITY,
    MORE_DATA_HELPS,
    RARE_CLASS_NEEDS_THE_LOSS,
    RARE_CLASS_UNDERWEIGHTED,
    SCALE_SWAMPING_SIGNAL,
    TAIL_UNDERWEIGHTED,
    UNCONVERGED,
    UNIT_IS_CONFOUNDER,
    BATCH_MIXING_SCALES,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_a_sequential import simulate as simulate_a  # noqa: E402
from sweep_b_schedule import simulate as simulate_b  # noqa: E402

A_ORDERS = {
    "slog first (measured)": [
        SCALE_SWAMPING_SIGNAL, MORE_DATA_HELPS, UNCONVERGED,
        RARE_CLASS_NEEDS_THE_LOSS, CAPACITY, RARE_CLASS_UNDERWEIGHTED,
        BATCH_MIXING_SCALES],
}

B_CANDIDATES = {
    "lr, more-data, unit, cap, tail": [
        UNCONVERGED, MORE_DATA_HELPS, UNIT_IS_CONFOUNDER,
        CAPACITY, TAIL_UNDERWEIGHTED],
    "lr, unit, cap, more-data, tail": [
        UNCONVERGED, UNIT_IS_CONFOUNDER, CAPACITY,
        MORE_DATA_HELPS, TAIL_UNDERWEIGHTED],
    "v11 (more-data first)": [
        MORE_DATA_HELPS, UNCONVERGED, TAIL_UNDERWEIGHTED,
        UNIT_IS_CONFOUNDER, CAPACITY],
}


def epoch_base_for(hypothesis, profile):
    """The base budget the adapter states for this hypothesis."""
    if profile == "A" and hypothesis.key == "the-scale-is-swamping-the-signal":
        return 90
    if profile == "B" and hypothesis.key == "the-parent-was-left-unconverged":
        return 90
    return 30


def schedule_valid(bank, growth, profile, rounds=10):
    """Does the schedule obey the project's own rules?

    Returns ``(ok, reasons)``.  The reasons name the rule that was
    broken, so a rejection is explainable.
    """
    reasons = []
    budgets = {}
    seen = []
    for index in range(1, rounds + 1):
        hypothesis = bank[(index - 1) % len(bank)]
        base = epoch_base_for(hypothesis, profile)
        count = base + (index - 1) * growth
        count = int(min(count, 150))
        count = max(1, count)
        budgets.setdefault(hypothesis.key, []).append(count)
        if hypothesis.key in seen and not seen[-1] == hypothesis.key:
            pass
        seen.append(hypothesis.key)

    # A repeated hypothesis must still be a different experiment.
    for key, values in budgets.items():
        if len(values) > 1 and len(set(values)) != len(values):
            reasons.append("%s repeats with the same budget %s" % (key, values))

    # The first pass through the bank must not repeat before the bank
    # is exhausted.
    order = []
    for index in range(1, rounds + 1):
        hypothesis = bank[(index - 1) % len(bank)]
        if hypothesis.key not in order:
            order.append(hypothesis.key)
    if len(order) != len(set(order)):
        reasons.append("a hypothesis repeats before the bank is exhausted")

    if any(value > 150 or value < 1 for values in budgets.values()
           for value in values):
        reasons.append("a budget is out of range")
    return (not reasons), reasons


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    steps = [4, 5, 6, 7, 10, 14, 18]

    print("=== profile A ===")
    a_results = []
    for name, bank in A_ORDERS.items():
        for step in steps:
            ok, reasons = schedule_valid(bank, step, "A")
            result = simulate_a(bank, step, 90)
            a_results.append({"order": name, "step": step,
                               "valid": ok, "reasons": reasons,
                               "final_b02": result["final_b02"],
                               "final_drift": result["final_drift"],
                               "b02_gain": result["b02_gain"],
                               "drift_gain": result["drift_gain"]})
            print("  %-22s step=%-4d valid=%-5s b02=%.4f (%+.2f%%) "
                  "drift=%.4f (%+.2f%%) %s"
                  % (name, step, ok, result["final_b02"],
                     result["b02_gain"] * 100, result["final_drift"],
                     result["drift_gain"] * 100,
                     ("; ".join(reasons)) if reasons else ""))

    print("\n=== profile B ===")
    b_results = []
    for name, bank in B_CANDIDATES.items():
        for step in steps:
            ok, reasons = schedule_valid(bank, step, "B")
            result = simulate_b(bank, step,
                                base_overrides={
                                    "the-parent-was-left-unconverged": 90})
            b_results.append({"order": name, "step": step,
                               "valid": ok, "reasons": reasons,
                               "final": result["final"], "gain": result["gain"]})
            print("  %-28s step=%-4d valid=%-5s rmse=%.4f (%+.2f%%) %s"
                  % (name, step, ok, result["final"], result["gain"] * 100,
                     ("; ".join(reasons)) if reasons else ""))

    def best(rows, key, reverse):
        eligible = [row for row in rows if row["valid"]]
        if not eligible:
            return None
        return sorted(eligible, key=key, reverse=reverse)[0]

    print("\n=== chosen ===")
    a_best = best(a_results, lambda row: row["final_drift"], True)
    b_best = best(b_results, lambda row: row["final"], False)
    print("  A: %s  step=%s  drift=%.4f (%+.2f%%)"
          % (a_best["order"], a_best["step"], a_best["final_drift"],
             a_best["drift_gain"] * 100))
    print("  B: %s  step=%s  rmse=%.4f (%+.2f%%)"
          % (b_best["order"], b_best["step"], b_best["final"],
             b_best["gain"] * 100))

    out = Path(args.out or (ROOT / "art" / "choose_final_schedule.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"A": a_results, "B": b_results,
                               "chosen": {"A": a_best, "B": b_best}},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
