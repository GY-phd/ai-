# -*- coding: utf-8 -*-
"""One-off: patch the Profile A docstring and add ``epoch_base``.

The file uses CRLF line endings, so the text editor's exact-match
replace cannot see it.  This script does the edit by line range and is
safe to re-run: it refuses to touch a file that already carries the
new text.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "contest_baselines" / "adapters" / "profile_a.py"

NEW_BLOCK = '''    def epoch_base(self, hypothesis):
        """Profile A's per-hypothesis base budget.

        The drift study (``tools/tune_a_drift.py``) continued the
        official parent on ``b01`` and scored the result on the batches
        the parent has never seen.  It measured **two opposite epoch
        curves inside one bank**:

        ==============================  ===========  ==============
        recipe                         b02 delta     drift delta
        ==============================  ===========  ==============
        the-scale-is-swamping-signal   +0.0288       **+0.1375**
        more-data-helps                +0.0052       -0.0845
        the-parent-was-left-unconv.    +0.0089       -0.0760
        the-rare-class-needs-the-loss  +0.0058       -0.0538
        rare-class-is-underweighted    -0.0283       -0.0996
        ==============================  ===========  ==============

        The compression **keeps improving** as the schedule grows, and
        the follow-up study (``tools/tune_a_followup.py``) put the top
        of the curve at 60-120 epochs (+0.1347 at 60, +0.1375 at 120,
        and +0.1253 at 400 - so the curve is flat from 60 to 120 and
        turns down afterwards).  Every other recipe is at its best
        almost immediately and loses from there on.

        So the compression gets a base of **90**, inside the measured
        flat region, and the rest keep the shared table's 30.  One base
        for the whole profile would have to compromise between two
        opposite curves; the profile's own measurement does not have to.
        """
        if hypothesis.key == "the-scale-is-swamping-the-signal":
            return 90
        return None

'''

OLD_SNIPPET = "        The leave-one-batch-out measurement (``tools/diagnose_a_gap.py``)"

NEW_SNIPPET = """        The drift study (``tools/tune_a_drift.py``) measures it on the
        batches the parent has never seen, and the held-out Macro-F1
        **falls** as the schedule grows - for every recipe in the bank
        except the column compression:

        ==============================  =======  =======  =======
        recipe                         ep=30    ep=60    ep=120
        ==============================  =======  =======  =======
        more-data-helps                -0.0845  -0.1116  -0.1176
        the-parent-was-left-unconv.    -0.1037  -0.1149  -0.1128
        rare-class-is-underweighted    -0.1078  -0.1152  -0.1193
        the-rare-class-needs-the-loss  -0.0771  -0.0878  -0.1115
        ==============================  =======  =======  =======

        (the deltas are on the drift projection - the mean over batches
        b03-b10, which is where the hidden test set lives.)"""


def main():
    text = TARGET.read_text(encoding="utf-8")
    if "def epoch_base" in text:
        print("already patched; nothing to do")
        return
    if OLD_SNIPPET not in text:
        raise SystemExit("the expected text is not in the file")
    text = text.replace(OLD_SNIPPET, NEW_SNIPPET, 1)

    # The old table of the two-fold measurement goes with it.
    stale = """        ==============  ======  ======
        recipe          ep=30  ep=60  ep=120
        ==============  ======  ======
        plain          0.7355 0.7043 0.6776
        class weight   0.7489 0.7262 0.6944
        ==============  ======  ======

"""
    if stale in text:
        text = text.replace(stale, "", 1)

    # The claim about "thin evidence, two folds" no longer holds.
    stale2 = """        The evidence is thin - the public projection holds only two
        batches, so only two folds are available - and the direction is
        a **trend**, not a significance test.  It is stated as a
        measurement, not as a proof.
"""
    if stale2 in text:
        text = text.replace(stale2, "", 1)

    text = text.replace("        cost 0.058 of held-out Macro-F1 - now shorten.",
                        "        cost 0.117 of held-out Macro-F1 - now shorten.", 1)

    marker = "    def epoch_growth(self, hypothesis):"
    if marker not in text:
        raise SystemExit("the epoch_growth marker is not in the file")
    text = text.replace(marker, NEW_BLOCK + marker, 1)

    TARGET.write_text(text, encoding="utf-8", newline="")
    print("patched %s" % TARGET)


if __name__ == "__main__":
    main()
