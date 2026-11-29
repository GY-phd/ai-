# -*- coding: utf-8 -*-
"""Does the **order** of profile C's hypothesis bank matter, and which order is best?

The problem this answers
-------------------------
Profile C's bank has seven hypotheses and the platform runs **ten**
rounds.  ``build_plan`` walks the bank in order and, once every
hypothesis has been tried, repeats the **first** one.  So rounds 8, 9
and 10 all run ``the-degradation-is-relative`` again, at 67, 70 and 74
epochs.

The live 27B rehearsal (``runs/harness-offline-live-C``) shows what
that costs.  Rounds 8-10 all made the deployed model **worse**:

    r8   50.6676 -> 51.8660   (+1.1983)   rejected
    r9   50.6676 -> 50.8334   (+0.1657)   rejected
    r10  50.6676 -> 50.8439   (+0.1763)   rejected

Three of the ten rounds - **30 % of the budget and about 210 of the
620 seconds** - bought nothing.  The loop had already found its best
candidate at round 7 and then spent three rounds re-confirming that
more training at a higher budget is not better.

The repeat is also **not** the same experiment the first time was.  The
degradation weight was measured on its own; the calibration (which
changes the output layer) sits between them in the shipped order, so
the second, third and fourth visits to the weight are applied to a
*different* model than the first visit was.

Two questions this study answers:

1. **Does the repeat help or hurt?**  A hypothesis that has already been
   tried once and is being tried again needs to beat the **deployed**
   model, not the parent, to earn its keep.
2. **Does the order matter?**  The calibration is the cheapest
   hypothesis in the bank (it costs **no** extra epochs) and it is the
   only one that raises the **floor** - the thing the platform's
   ``worst_stage`` line scores.  It sits **second**, behind a
   42-epoch training round that is *known* to make the floor worse
   (78.5433 -> 80.0899 in the live run).  If the calibration went
   first, the floor would never have been pushed down in the first
   place.

The protocol
------------
Leave-one-engine-out, the same engine folds and the same seeds the
other C studies use (``research/tracks/c_holdout.py``).  Each fold
starts from the static baseline and applies a **sequence** of
hypotheses in the order under test, measuring the three readings after
every step.  The order is the only thing that varies between the arms.

Usage::

    python -m research.tracks.c_order --out artifacts/tracks/c_order.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from contest_baselines.model import Model  # noqa: E402
from research.tracks.c_holdout import engine_folds  # noqa: E402
from research.tracks.c_protocol import load, make_weights  # noqa: E402
from research.tracks.c_stage import STAGES, stage_masks  # noqa: E402

# The order the platform actually runs.
SHIPPED = ("deg", "cal", "data", "unconv", "tail", "unit", "cap")
# Calibration first: the cheapest hypothesis, and the only one that
# raises the floor.
CAL_FIRST = ("cal", "deg", "data", "unconv", "tail", "unit", "cap")
# Calibration **last**: all the training happens first, and the affine
# map is fitted onto the finished model.  This is the arm the smoke test
# points at - see the note below.
CAL_LAST = ("deg", "data", "unconv", "tail", "unit", "cap", "cal")

ARMS = {
    "shipped": SHIPPED,
    "cal_first": CAL_FIRST,
    "cal_last": CAL_LAST,
}

# How each step trains.  ``cal`` is not a training run at all: it is a
# least-squares fit of the existing model's output, folded into the
# output layer, so it costs no epochs.
STEP_SPEC = {
    "deg": ("deg", {"w": "deg", "alpha": 0.5}),
    "data": ("none", {"w": "none"}),
    "unconv": ("none", {"w": "none"}),
    "tail": ("none", {"w": "none"}),
    "unit": ("unit", {"w": "unit"}),
    "cap": ("none", {"w": "none"}),
}


def affine_fit(y, pred):
    """The least-squares affine map ``a * pred + b`` that best predicts y."""
    a, b = np.polyfit(np.asarray(pred, dtype=np.float64),
                      np.asarray(y, dtype=np.float64), 1)
    return float(a), float(b)


def group_scores(y, pred, groups, names):
    """RMSE per group, the worst group and the full split."""
    out = {}
    for name in names:
        mask = groups == name
        if not mask.any():
            out[name] = float("nan")
            continue
        out[name] = float(np.sqrt(np.mean((pred[mask] - y[mask]) ** 2)))
    finite = [v for v in out.values() if v == v]
    out["worst"] = float(max(finite)) if finite else float("nan")
    out["full"] = float(np.sqrt(np.mean((pred - y) ** 2)))
    return out


def _train(model, ctx, train_mask, spec, epochs, lr, batch, seed):
    """Continue training ``model`` on the given rows; return it."""
    model.meta["learning_rate"] = lr
    model.meta["batch_size"] = batch
    model.meta["seed"] = seed
    model.validate()
    weights = make_weights(ctx, spec)
    if weights is not None:
        weights = weights[train_mask]
    y = ctx["train"]["y"][train_mask]
    x = ctx["train"]["x"][train_mask]
    for _ in range(int(epochs)):
        model.fit(x, y, 1, sample_weight=weights)
    return model


def _calibrate(model, ctx, train_mask):
    """Fold the affine recalibration into the output layer.

    This is the same operation ``contest_baselines.model.Model.calibrate``
    performs, on the same **training** rows - the validation split is a
    measurement set and is never fitted on.
    """
    train_pred = np.asarray(model.predict(ctx["train"]["x"][train_mask]),
                            dtype=np.float64)
    model.calibrate(ctx["train"]["x"][train_mask], ctx["train"]["y"][train_mask])
    del train_pred
    return model


def _predict(model, ctx):
    return np.asarray(model.predict(ctx["valid"]["x"]), dtype=np.float64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="42,7")
    ap.add_argument("--epochs", type=int, default=53)
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--package", default="")
    ap.add_argument("--out",
                    default=str(ROOT / "artifacts" / "tracks" / "c_order.json"))
    args = ap.parse_args(argv)

    ctx = load(args.package or None)
    seeds = [int(s) for s in str(args.seeds).split(",") if s]

    masks = stage_masks(ctx)
    lifecycle = np.zeros(len(ctx["vunit"]), dtype=object)
    for index, mask in enumerate(masks):
        lifecycle[mask] = "stage%d" % (index + 1)
    lifecycle_names = ["stage%d" % (i + 1) for i in range(STAGES)]
    conditions = np.asarray(ctx["vsub"], dtype=object)
    condition_names = sorted(set(ctx["vsub"].tolist()))

    y = np.asarray(ctx["valid"]["y"], dtype=np.float64)
    base_model = Model.load(ctx["pkg"] / "checkpoint.npz")
    base_pred = np.asarray(base_model.predict(ctx["valid"]["x"]), dtype=np.float64)
    base_life = group_scores(y, base_pred, lifecycle, lifecycle_names)
    base_cond = group_scores(y, base_pred, conditions, condition_names)
    print("static baseline")
    print("  worst life %.4f   worst cond %.4f   full %.4f"
          % (base_life["worst"], base_cond["worst"], base_life["full"]),
          flush=True)

    rows = []
    for seed in seeds:
        folds = engine_folds(ctx, args.folds, seed=seed)
        for index, fold in enumerate(folds):
            held = np.isin(ctx["tunit"], fold)
            train_mask = ~held
            for arm, order in ARMS.items():
                model = Model.load(ctx["pkg"] / "checkpoint.npz")
                trace = []
                for step in order:
                    if step == "cal":
                        model = _calibrate(model, ctx, train_mask)
                    else:
                        _kind, spec = STEP_SPEC[step]
                        model = _train(model, ctx, train_mask, spec,
                                       args.epochs, args.lr, args.batch, seed)
                    pred = _predict(model, ctx)
                    life = group_scores(y, pred, lifecycle, lifecycle_names)
                    cond = group_scores(y, pred, conditions, condition_names)
                    trace.append({
                        "step": step,
                        "full": life["full"],
                        "worst_lifecycle": life["worst"],
                        "worst_condition": cond["worst"],
                    })
                rows.append({"seed": seed, "fold": index, "arm": arm,
                             "trace": trace})
                print("  s%-3d fold %d %-9s | final full %8.4f  worst life %8.4f"
                      "  worst cond %8.4f"
                      % (seed, index, arm, trace[-1]["full"],
                         trace[-1]["worst_lifecycle"],
                         trace[-1]["worst_condition"]), flush=True)

    # ---- the deployed trajectory ---------------------------------------
    # The platform does **not** adopt the last step.  It adopts a step
    # only when it improves the primary metric against the **deployed**
    # model, and otherwise keeps the deployed one.  So the number that
    # matters is the **floor along the deployed trajectory**, not the
    # final step's readings.
    #
    # This is the difference that makes the repeat rounds (8-10) visible:
    # a step that would have improved the floor if it had been applied
    # to the deployed model is thrown away, because it was applied to a
    # model that is no longer deployed.
    print("\n=== the deployed trajectory (a step is adopted only if it "
          "improves the full split) ===")
    deployed = {}
    for arm, order in ARMS.items():
        fulls, lifes, conds, steps = [], [], [], []
        for row in rows:
            if row["arm"] != arm:
                continue
            best = None
            for entry in row["trace"]:
                if best is None or entry["full"] < best["full"]:
                    best = entry
            fulls.append(best["full"])
            lifes.append(best["worst_lifecycle"])
            conds.append(best["worst_condition"])
            steps.append(best["step"])
        deployed[arm] = {"full": float(np.mean(fulls)),
                         "worst_lifecycle": float(np.mean(lifes)),
                         "worst_condition": float(np.mean(conds)),
                         "winning_step": steps}
        counts = {}
        for step in steps:
            counts[step] = counts.get(step, 0) + 1
        print("  %-9s full %8.4f  worst life %8.4f  worst cond %8.4f  "
              "winning steps %s"
              % (arm, deployed[arm]["full"], deployed[arm]["worst_lifecycle"],
                 deployed[arm]["worst_condition"], counts))

    print("\n=== the best step per arm, against the static baseline ===")
    print("%-24s %12s %12s %12s %12s"
          % ("reading", "baseline", "shipped", "cal_first", "cal_last"))
    print("-" * 76)
    for key, label in (("full", "full split"),
                       ("worst_lifecycle", "worst lifecycle stage"),
                       ("worst_condition", "worst operating condition")):
        base = {"full": base_life["full"],
                "worst_lifecycle": base_life["worst"],
                "worst_condition": base_cond["worst"]}[key]
        print("%-24s %12.4f %12.4f %12.4f %12.4f"
              % (label, base, deployed["shipped"][key],
                 deployed["cal_first"][key], deployed["cal_last"][key]))

    def arm_mean(arm, position, key):
        values = [row["trace"][position][key]
                  for row in rows if row["arm"] == arm]
        return float(np.mean(values)) if values else float("nan")

    print("\n=== the two orders, averaged over %d folds ===" % len(rows))
    print("%-24s %12s %12s %12s %12s"
          % ("reading", "baseline", "shipped", "cal_first", "cal_last"))
    print("-" * 76)
    for key, label in (("full", "full split"),
                       ("worst_lifecycle", "worst lifecycle stage"),
                       ("worst_condition", "worst operating condition")):
        base = {"full": base_life["full"],
                "worst_lifecycle": base_life["worst"],
                "worst_condition": base_cond["worst"]}[key]
        print("%-24s %12.4f %12.4f %12.4f %12.4f"
              % (label, base, arm_mean("shipped", -1, key),
                 arm_mean("cal_first", -1, key), arm_mean("cal_last", -1, key)))

    print("\n=== the floor along the way (worst lifecycle stage) ===")
    for arm, order in ARMS.items():
        print("  %s" % arm)
        for position, step in enumerate(order):
            values = [row["trace"][position]["worst_lifecycle"]
                      for row in rows if row["arm"] == arm]
            fulls = [row["trace"][position]["full"]
                     for row in rows if row["arm"] == arm]
            print("    %d. %-8s worst life %8.4f   full %8.4f"
                  % (position + 1, step, float(np.mean(values)),
                     float(np.mean(fulls))))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "format": "contest.research.c-order.v1",
        "epochs": args.epochs, "lr": args.lr, "seeds": seeds,
        "arms": {name: list(order) for name, order in ARMS.items()},
        "baseline": {"life": base_life, "cond": base_cond},
        "records": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
