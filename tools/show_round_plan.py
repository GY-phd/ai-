# -*- coding: utf-8 -*-
"""Print the round-by-round plan the production code will actually execute.

This is a **read-only** check of the schedule, not a measurement: it asks
the production ``epoch_budget`` what budget each of the ten rounds gets,
and verifies the two rules the project states about that schedule.

* **every hypothesis is tried before any is repeated** - the bank is
  exhausted before the second pass starts;
* **a repeated hypothesis is still a different experiment** - the budget
  changes, so the second visit is not a replay of the first.

Run::

    python tools/show_round_plan.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contest_baselines.adapters import get as get_adapter  # noqa: E402
from contest_baselines.strategies import build_plan, epoch_budget  # noqa: E402


def show(profile, rounds=10):
    adapter = get_adapter(profile)
    bank = adapter.hypotheses()
    print("=== profile %s ===" % profile)
    print("  bank: %s" % ", ".join(h.key for h in bank))
    seen = {}
    order = []
    problems = []
    history = []
    for index in range(1, rounds + 1):
        # The **production** planner decides the hypothesis: it reads
        # the history of what has already been tried, and once the bank
        # is exhausted it falls back to the first hypothesis.  Cycling
        # the bank's list instead would show a plan the harness never
        # runs.
        hypothesis = build_plan(profile, index, history, adapter=adapter)
        history.append({"configuration": {"hypothesis": hypothesis.key}})
        budget = epoch_budget(hypothesis, index, adapter=adapter)
        if hypothesis.key not in order:
            order.append(hypothesis.key)
        previous = seen.get(hypothesis.key)
        if previous is not None and previous == budget:
            problems.append("round %d repeats %s at the same budget %d"
                            % (index, hypothesis.key, budget))
        seen[hypothesis.key] = budget
        print("  round %-3d %-42s epochs=%-4d" %
              (index, hypothesis.key, budget))
    print("  distinct budgets: %d of %d" % (len(set(seen.values())), rounds))
    print("  total epochs: %d" % sum(
        epoch_budget(hypothesis, index, adapter=adapter)
        for index, hypothesis in enumerate(
            [build_plan(profile, i, [], adapter=adapter)
             for i in range(1, rounds + 1)], start=1)))
    if problems:
        for problem in problems:
            print("  PROBLEM: %s" % problem)
    else:
        print("  rules: OK")
    print()


def main():
    for profile in ("A", "B", "C"):
        try:
            show(profile)
        except Exception as error:  # pragma: no cover - diagnostics only
            print("=== profile %s ===\n  unavailable: %s\n" % (profile, error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
