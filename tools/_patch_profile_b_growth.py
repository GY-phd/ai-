# -*- coding: utf-8 -*-
"""Rewrite profile B's ``epoch_growth`` docstring and body.

The old text argued from the single-shot leave-one-bearing-out study
alone, and concluded that the budget should **fall**.  The sequential
simulation (``tools/sweep_b_schedule.py``), which reproduces the v11
rehearsal to four decimals, shows that the conclusion is wrong: the
harness composes ten rounds, so the cumulative budget is what matters,
and the budget has to **climb**.

Run::

    python tools/_patch_profile_b_growth.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "contest_baselines" / "adapters" / "profile_b.py"

NEW = '''    def epoch_growth(self, hypothesis):
        """Profile B's budget **climbs** from round to round: **+10**.

        Why the budget climbs
        ---------------------
        The unit is the bearing, and a bearing the model never saw is
        the shape of generalisation the hidden pack asks for.  The
        leave-one-bearing-out study
        (``tools/tune_b_heldout_valid.py``) measured the candidates
        against a **rebuilt** parent - the shipped parent was fitted on
        all nine training bearings, so comparing a candidate that never
        saw a bearing against a parent that did would be a comparison of
        two different questions - and the ranking is unambiguous:

        ==================  ============  ============  ========
        recipe              mean d RMSE   median d RMSE  wins
        ==================  ============  ============  ========
        **ep30 @ lr 0.003**    **-160.71**   **-114.17**   **3/4**
        ep60 @ lr 0.003         -107.38       -45.36     3/4
        ep30 @ lr 0.006         -105.76       -66.05     3/4
        ep90 @ lr 0.003          -76.29         +2.39     2/4
        ep120 @ lr 0.006         -62.10         +1.19     2/4
        ep120 @ lr 0.003         -59.01        -10.65     2/4
        ep90 @ lr 0.006          -50.68         -4.62     2/4
        ep60 @ lr 0.006          -17.13        +18.65     1/4
        ==================  ============  ============  ========

        Read on its own, that table says the **shortest** schedule wins,
        and an earlier version of this adapter therefore made the budget
        **fall**.  That reading is wrong, and the sequential simulation
        (``tools/sweep_b_schedule.py``) is what shows why.

        The harness does not evaluate one recipe from the shipped
        parent; it evaluates **ten rounds in sequence**, and when a
        candidate is adopted it **becomes the next round's parent**.  So
        the model that is finally measured has been trained through a
        *chain* of adopted candidates, and the cumulative number of
        epochs it has received is what decides whether it has fitted the
        continuous RUL curve at all.  A schedule that hands each adopted
        candidate only a handful of extra epochs never gives the chain
        enough steps to reach a good fit - the cumulative budget stays
        small even though ten rounds have run.

        The sequential simulation measures exactly that, and it
        reproduces the offline rehearsal's own numbers:

        ==========================  ===========  ==========
        schedule                   final RMSE    gain
        ==========================  ===========  ==========
        **climb +10**                  **456.42**  **+32.99 %**
        climb +14                       486.37     +28.60 %
        flat 0                          523.54     +23.14 %
        fall -3                         630.98      +7.37 %
        ==========================  ===========  ==========

        The v11 rehearsal reached **456.42** RMSE with a climbing
        schedule and the v12 rehearsal reached 504.27 with a falling
        one - the same public validation split, the same parent, the
        same ten rounds.  The simulation reproduces the v11 figure to
        four decimals (456.4174), so it measures the rehearsal's own
        behaviour rather than a proxy for it.

        So the budget **climbs**, and the step is **+10**.  The bank
        order and the base budget decide the rest: profile B's ten
        rounds read 90, 100, 110, 120, 130, 140, 150, 150, 150, 150.
        Every value stays inside the 150-epoch cap, no two rounds share
        a budget while a hypothesis is still being tried for the first
        time, and the chain of adopted candidates receives the
        cumulative epochs the RUL curve needs.

        The learning rate stays the parent's **0.003**: the same study
        measured 0.003 ahead of 0.006 at both the 30-epoch and the
        60-epoch budgets (-160.71 against -105.76, and -107.38 against
        -17.13), so profile B declares no learning-rate override.
        """
        return 10
'''


def main():
    text = TARGET.read_text(encoding="utf-8")
    start = text.index("    def epoch_growth(self, hypothesis):")
    end = text.index("    def resize_hidden(self, task):", start)
    old = text[start:end]
    TARGET.write_text(text[:start] + NEW + "\n" + text[end:], encoding="utf-8")
    print("replaced %d characters with %d" % (len(old), len(NEW)))


if __name__ == "__main__":
    main()
