# -*- coding: utf-8 -*-
"""Follow-up measurements for profile A, on the batches the parent never saw.

Two questions the drift study (``tools/tune_a_drift.py``) opened:

1. ``capacity-is-overfitting`` is a **no-op** for profile A.  The
   hypothesis migrates the weights to ``adapter.resize_hidden(task)``,
   and profile A's resize target is **32** - which is exactly the
   width the official parent already has.  A migration to the width the
   model already has changes nothing, so the hypothesis can never test
   its claim.  This script measures what a genuinely narrower and a
   genuinely wider migration do.

2. The epoch curves are **not** all the same shape.  The column
   compression improves as the schedule grows; every other recipe
   degrades.  A single per-profile growth step cannot serve both, so
   the growth has to be decided **per hypothesis**.

Run:

    python tools/tune_a_followup.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from contest_baselines.adapters.profile_a import GasAdapter  # noqa: E402
from contest_baselines.metrics import macro_f1  # noqa: E402
from contest_baselines.model import Model  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_a_drift import (  # noqa: E402
    PACKAGE,
    load_batches,
    train_slice,
)

ADAPTER = GasAdapter()


def score(model, x, y):
    return macro_f1(y, model.predict(x).argmax(axis=1))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    parent_path = PACKAGE / "checkpoint.npz"
    batches = load_batches()
    train = train_slice(batches)
    held = {name: (x, y) for name, x, y in batches if name != "b01"}
    drift = [held["b%02d" % i] for i in range(3, 11)]
    b02 = [held["b02"]]

    parent = Model.load(parent_path)
    base_drift = float(np.mean([score(parent, x, y) for x, y in drift]))
    base_b02 = float(np.mean([score(parent, x, y) for x, y in b02]))
    print("parent  hidden=%d  b02=%.6f  drift=%.6f"
          % (parent.meta["hidden"], base_b02, base_drift))

    rows = []

    # ------------------------------------------------------------ question 1
    print("\n=== capacity: migrate to a genuinely different width ===")
    for width in (8, 16, 24, 48, 64):
        for epochs in (20, 60, 120):
            model = Model.load(parent_path)
            try:
                migration = model.resize(width, seed=model.meta["seed"])
            except Exception as error:  # noqa: BLE001
                print("  h=%-3d ep=%-4d FAILED %s" % (width, epochs, error))
                continue
            model.fit(train["x"], train["y"], epochs)
            d = float(np.mean([score(model, x, y) for x, y in drift])) - base_drift
            b = float(np.mean([score(model, x, y) for x, y in b02])) - base_b02
            rows.append({"kind": "capacity", "width": width, "epochs": epochs,
                         "drift_delta": d, "b02_delta": b})
            print("  h=%-3d ep=%-4d migration=%-38s b02=%+.6f drift=%+.6f"
                  % (width, epochs, json.dumps(migration, ensure_ascii=False),
                     b, d))

    # ------------------------------------------------------------ question 2
    print("\n=== slog: how far does the epoch curve keep climbing? ===")
    for epochs in (60, 90, 120, 180, 240, 300, 400):
        model = Model.load(parent_path)
        model.set_feature_transform("slog", train["x"])
        model.fit(train["x"], train["y"], epochs)
        d = float(np.mean([score(model, x, y) for x, y in drift])) - base_drift
        b = float(np.mean([score(model, x, y) for x, y in b02])) - base_b02
        rows.append({"kind": "slog", "epochs": epochs,
                     "drift_delta": d, "b02_delta": b})
        print("  ep=%-4d b02=%+.6f drift=%+.6f" % (epochs, b, d))

    out = Path(args.out or (ROOT / "art" / "tune_A_followup.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"base_b02": base_b02, "base_drift": base_drift,
                               "rows": rows}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
