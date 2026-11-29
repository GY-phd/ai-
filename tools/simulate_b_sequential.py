# -*- coding: utf-8 -*-
"""Profile B, simulated **sequentially** - the way the harness actually runs.

Why this exists
---------------
The single-shot drift study (``tools/tune_b_drift.py``) continued the
*shipped* parent by one recipe and scored it.  That is the right
measurement for **round 1**, but the harness does not do that for ten
rounds: when a candidate is adopted it **becomes the next round's
parent**, so the rounds compose.

That composition is what the sequential simulation reproduces, and it
is the reason the offline rehearsal's profile B came out *worse* after
the epoch schedule was changed:

* the old schedule **climbed** (30, 40, 60, 70, 80, 80, 90, 100, 110,
  120), so a run that adopted a candidate kept training it, and the
  adopted model ended up with several hundred cumulative epochs;
* the new schedule **falls**, so a run that adopts a candidate trains it
  for less each round and the final model carries fewer epochs.

The v11 rehearsal reached 456.42 RMSE with the climbing schedule and
the v12 rehearsal reached 504.27 with the falling one - on the same
public validation split.  So the direction is settled by the rehearsal,
not by the single-shot study, and this script settles it *properly*.

The protocol
------------
Each round:

1. the parent is the currently selected model;
2. the candidate is the parent continued by the hypothesis's recipe for
   that round's budget, through the production ``prepare()``;
3. both are scored on the platform's public validation split - which
   holds the three ``*_4`` bearings the parent has **never seen**;
4. the candidate is adopted if it improves, and then **becomes the next
   round's parent**.

The hypothesis order is the adapter's bank order, so the schedule that
wins here is the one the run will actually take.

Run:

    python tools/simulate_b_sequential.py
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

from contest_baselines.adapters.profile_b import BearingAdapter  # noqa: E402
from contest_baselines.data import read_rows  # noqa: E402
from contest_baselines.metrics import rmse  # noqa: E402
from contest_baselines.model import Model  # noqa: E402
from contest_baselines.strategies import epoch_budget, prepare  # noqa: E402

PACKAGE = Path(r"D:\GY\cpu\cpu-b-rul-20261110-v1")
ADAPTER = BearingAdapter()


def load_split(path):
    rows = read_rows(path, "regression")
    return rows["ids"], rows["x"], rows["y"]


def run(growth, base_overrides, rounds=10, seed=42, verbose=True):
    """One simulated run, with the given epoch schedule.

    ``growth`` is the per-round step and ``base_overrides`` maps a
    hypothesis key to the base budget it starts from.  The model is
    carried forward exactly as the harness carries it.
    """
    train_ids, train_x, train_y = load_split(PACKAGE / "public" / "train.jsonl")
    val_ids, val_x, val_y = load_split(PACKAGE / "public" / "validation.jsonl")
    train = {"x": train_x, "y": train_y, "ids": train_ids}
    units = ADAPTER.groups(val_ids)
    unique = sorted(set(units))

    class _Adapter(ADAPTER.__class__):
        def epoch_growth(self, hypothesis):
            return growth

        def epoch_base(self, hypothesis):
            return base_overrides.get(hypothesis.key)

    adapter = _Adapter()
    bank = ADAPTER.hypotheses()

    parent = Model.load(PACKAGE / "checkpoint.npz")
    parent_state = {name: value for name, value in parent.params.items()}
    parent_meta = dict(parent.meta)
    parent_mean, parent_scale = parent.mean, parent.scale
    parent_first = {k: v.copy() for k, v in parent.first.items()}
    parent_second = {k: v.copy() for k, v in parent.second.items()}

    def current():
        model = Model.load(PACKAGE / "checkpoint.npz")
        model.params = {k: v.copy() for k, v in parent_state.items()}
        model.meta = dict(parent_meta)
        model.mean = parent_mean.copy()
        model.scale = parent_scale.copy()
        model.first = {k: v.copy() for k, v in parent_first.items()}
        model.second = {k: v.copy() for k, v in parent_second.items()}
        return model

    base_value = rmse(val_y, current().predict(val_x))
    best = base_value
    log = []
    tried = []

    for index in range(1, rounds + 1):
        hypothesis = bank[(index - 1) % len(bank)]
        tried.append(hypothesis.key)
        budget = epoch_budget(hypothesis, index, adapter=adapter)
        model = current()
        x, y, changed = prepare(hypothesis, model, train, "B", seed,
                                adapter=adapter)
        model.fit(x, y, budget,
                  sample_weight=getattr(model, "sample_weight", None))
        value = rmse(val_y, model.predict(val_x))
        adopted = value < best - 1e-9
        if adopted:
            best = value
            parent_state = {k: v.copy() for k, v in model.params.items()}
            parent_meta = dict(model.meta)
            parent_mean, parent_scale = model.mean.copy(), model.scale.copy()
            parent_first = {k: v.copy() for k, v in model.first.items()}
            parent_second = {k: v.copy() for k, v in model.second.items()}
        log.append({"round": index, "hypothesis": hypothesis.key,
                    "epochs": budget, "rmse": value, "adopted": adopted})
        if verbose:
            print("  r%-3d %-38s ep=%-4d rmse=%.4f %s"
                  % (index, hypothesis.key, budget, value,
                     "ADOPTED" if adopted else ""))
    return {"baseline": base_value, "final": best,
            "gain": (base_value - best) / base_value, "rounds": log}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    schedules = [
        ("climb +10 (v11)", 10, {}),
        ("climb +10, lr base 90", 10,
         {"the-parent-was-left-unconverged": 90}),
        ("climb +7", 7, {}),
        ("climb +10, more-data 30", 10, {"more-data-helps": 30}),
        ("fall -3 (v12)", -3, {}),
        ("flat 0", 0, {}),
        ("climb +10, more-data 30, unit 30", 10,
         {"more-data-helps": 30, "the-unit-is-the-confounder": 30}),
        ("climb +10, more-data 30, unit 30, cap 40", 10,
         {"more-data-helps": 30, "the-unit-is-the-confounder": 30,
          "capacity-is-overfitting": 40}),
    ]

    results = []
    for label, growth, overrides in schedules:
        print("\n=== %s ===" % label)
        result = run(growth, overrides)
        print("  baseline=%.4f final=%.4f  gain=%+.2f%%"
              % (result["baseline"], result["final"], result["gain"] * 100))
        results.append({"schedule": label, "growth": growth,
                        "overrides": overrides,
                        "baseline": result["baseline"],
                        "final": result["final"], "gain": result["gain"],
                        "rounds": result["rounds"]})

    print("\n=== ranking ===")
    for item in sorted(results, key=lambda entry: entry["final"]):
        print("  %-42s final=%.4f  gain=%+.2f%%"
              % (item["schedule"], item["final"], item["gain"] * 100))

    out = Path(args.out or (ROOT / "art" / "simulate_B_sequential.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
