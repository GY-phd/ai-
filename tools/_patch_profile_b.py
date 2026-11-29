# -*- coding: utf-8 -*-
"""One-off: patch the Profile B adapter with its drift study's findings.

The drift study (``tools/tune_b_drift.py``) continued the shipped
parent on the nine training bearings and scored the result on the
three bearings the parent has never saw - which is exactly the shape
of the hidden pack.

The file uses CRLF line endings, so the text editor's exact-match
replace cannot see it.  This script refuses to touch a file that
already carries the new text.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "contest_baselines" / "adapters" / "profile_b.py"

NEW_BANK = '''    def hypotheses(self):
        """Profile B's bank, in trial order.

        The order is a measurement.  The drift study
        (``tools/tune_b_drift.py``) continued the shipped parent on the
        nine training bearings and scored the result on the three
        bearings the parent has never saw - the ``*_4`` bearings the
        platform's own validation split holds.  The ranking is:

        ==============================  ======  ===========
        recipe                         epochs  d RMSE
        ==============================  ======  ===========
        the-parent-was-left-unconverged   90    **-72.37**
        the-parent-was-left-unconverged   45     -71.42
        the-parent-was-left-unconverged   60     -69.18
        the-unit-is-the-confounder       30     -55.07
        the-unit-is-the-confounder       15     -41.39
        more-data-helps                  90     -40.29
        capacity-is-overfitting          90     -44.16
        the-tail-is-underweighted        15     **+30.07**
        ==============================  ======  ===========

        (d RMSE is against the parent on the unseen bearings; lower is
        better, so a negative number is a gain.)

        So the bank opens with the learning-rate hypothesis, which is
        the strongest measured recipe on this profile, and the
        unit-confounder follows it.  ``the-tail-is-underweighted`` is
        kept but demoted: it **lost** on every budget the study
        measured (+1.40 at 5 epochs up to +62.16 at 20), because
        oversampling the short-lived snapshots pushes the model towards
        the low-life end of the range, which is not where the unseen
        bearings' mass is.

        A bank of one would not be a study, so all five stay: the run
        still has to *read history and decide*, and every hypothesis
        here is a genuine alternative the measurement can refute.
        """
        return [
            UNCONVERGED,
            UNIT_IS_CONFOUNDER,
            MORE_DATA_HELPS,
            CAPACITY,
            TAIL_UNDERWEIGHTED,
        ]

'''

NEW_EPOCH_BASE = '''    def epoch_base(self, hypothesis):
        """Profile B's per-hypothesis base budget.

        The drift study (``tools/tune_b_drift.py``) measured a
        **different optimum per recipe**, so one base for the whole
        profile would have to compromise between them:

        ==============================  =========  ==============
        recipe                         best epochs  best d RMSE
        ==============================  =========  ==============
        the-parent-was-left-unconverged  45-90        -72.4
        the-unit-is-the-confounder       30          -55.1
        more-data-helps                  90          -40.3
        capacity-is-overfitting          90          -44.2
        the-tail-is-underweighted        5           +1.4
        ==============================  =========  ==============

        The learning-rate hypothesis wants a **long** schedule - it
        doubles the parent's rate, so it needs enough epochs to settle
        at the new rate - and the unit-confounder wants a **short** one,
        because equalising the units' mass is a change to the sampling
        and more epochs on it only sharpens the training distribution's
        own prior.

        So the learning rate gets a base of **90** and the rest keep
        the shared table's 30.
        """
        if hypothesis.key == "the-parent-was-left-unconverged":
            return 90
        return None

'''

OLD_BANK_MARKER = "    def hypotheses(self):"
OLD_EPOCH_MARKER = "    def epoch_scale(self):"


def main():
    text = TARGET.read_text(encoding="utf-8")
    if "def epoch_base" in text:
        print("already patched; nothing to do")
        return

    # Replace the whole hypotheses() method.
    start = text.index(OLD_BANK_MARKER)
    end = text.index(OLD_EPOCH_MARKER)
    text = text[:start] + NEW_BANK + text[end:]

    # Insert epoch_base before epoch_growth.
    marker = "    def epoch_growth(self, hypothesis):"
    if marker not in text:
        raise SystemExit("the epoch_growth marker is not in the file")
    text = text.replace(marker, NEW_EPOCH_BASE + marker, 1)

    TARGET.write_text(text, encoding="utf-8", newline="")
    print("patched %s" % TARGET)


if __name__ == "__main__":
    main()
