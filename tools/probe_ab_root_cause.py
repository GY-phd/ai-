# -*- coding: utf-8 -*-
"""Reproduce the platform's A/B behaviour offline and measure the levers.

The platform run (2026-11-29, run ``85e321988d2c8fb963d7e591d63558c8``)
shows two symptoms the offline rehearsal does not:

* the hypothesis bank never advances - profile A's ten rounds all ran
  ``more-data-helps``, profile B's ten rounds all ran ``more-data-helps``,
  and profile C's ten rounds all ran ``the-degradation-is-relative``;
* the first round of A and B lands far below what the same code reaches
  offline (A 0.7192 against 0.7410; B 663.91 against 456.42).

This script isolates both.  It replays the round sequence against the real
parent checkpoints and the real public projection, with the history
records shaped two ways - the shape the offline rehearsal produces (the
hypothesis **key**) and the shape the platform's own report shows (the
hypothesis **claim**) - and it measures the epoch and learning-rate
levers on the first round.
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

from contest_baselines.adapters import get as get_adapter  # noqa: E402
from contest_baselines.data import read_rows  # noqa: E402
from contest_baselines.metrics import primary_metric_value, score_metrics  # noqa: E402
from contest_baselines.model import Model  # noqa: E402
from contest_baselines.strategies import build_plan, epoch_budget, prepare  # noqa: E402

PACKAGES = {
    "A": Path(r"D:\GY\cpu\cpu-a-guide-20261110-v1"),
    "B": Path(r"D:\GY\cpu\cpu-b-rul-20261110-v1"),
    "C": Path(r"D:\GY\cpu\cpu-c-guide-20261110-v1"),
}


def load_profile(key):
    """Read the parent checkpoint and the public projection for one profile."""
    root = PACKAGES[key]
    model = Model.load(root / "checkpoint.npz")
    classes = list(model.meta.get("classes") or [])
    train = read_rows(root / "public" / "train.jsonl", model.meta["task"], classes)
    validation = read_rows(root / "public" / "validation.jsonl",
                            model.meta["task"], classes, train["paths"])
    return model, train, validation


def measure(model, data, profile_key):
    if model.meta["task"] == "classification":
        predicted = model.predict(data["x"]).argmax(axis=1)
    else:
        predicted = model.predict(data["x"])
    values = score_metrics(model.meta["task"], data["y"], predicted,
                           profile=profile_key)
    return primary_metric_value(model.meta["task"], values), values


def _key_of(record):
    """The hypothesis key a history record carries, wherever it lives."""
    direct = record.get("hypothesis")
    if isinstance(direct, str) and "-" in direct and " " not in direct:
        return direct
    configuration = record.get("configuration")
    if isinstance(configuration, dict):
        nested = configuration.get("hypothesis")
        if isinstance(nested, str):
            return nested
    return direct


def replay(key, rounds, history_shape):
    """Replay the round sequence and report the metric after every round."""
    model, train, validation = load_profile(key)
    adapter = get_adapter(key)
    history = []
    parent_value = measure(model, validation, key)[0]
    trace = [{"round": 0, "metric": parent_value, "hypothesis": "(parent)",
              "adopted": True}]
    for index in range(1, rounds + 1):
        hypothesis = build_plan(key, index, history, adapter=adapter)
        # The candidate continues from the **adopted** model, the way the
        # platform advances the parent from round to round.
        candidate = model
        if history_shape == "claim":
            record = {"hypothesis": hypothesis.claim,
                      "configuration": {"hypothesis": hypothesis.key}}
        else:
            record = {"hypothesis": hypothesis.key}
        x, y, changed = prepare(hypothesis, candidate, train, key,
                                 int(candidate.meta.get("seed", 42)),
                                 adapter=adapter)
        budget = epoch_budget(hypothesis, index, None, adapter=adapter)
        candidate.fit(x, y, budget,
                      sample_weight=getattr(candidate, "sample_weight", None))
        value = measure(candidate, validation, key)[0]
        better = (value > parent_value) if key == "A" else (value < parent_value)
        trace.append({"round": index, "metric": value,
                      "hypothesis": hypothesis.key, "epochs": budget,
                      "adopted": better})
        if better:
            parent_value = value
            model = candidate
        history.append(record)
    return trace


def first_round_sweep(key):
    """Measure the first round's levers on the real parent and projection."""
    model, train, validation = load_profile(key)
    adapter = get_adapter(key)
    base = measure(model, validation, key)[0]
    rows = []
    for epochs in (30, 60, 90, 120, 150):
        for rate in (None, 0.006):
            candidate = Model.load(PACKAGES[key] / "checkpoint.npz")
            x, y, _ = prepare(build_plan(key, 1, [], adapter=adapter),
                              candidate, train, key,
                              int(candidate.meta.get("seed", 42)),
                              adapter=adapter)
            if rate is not None:
                candidate.meta["learning_rate"] = rate
            candidate.fit(x, y, epochs)
            value = measure(candidate, validation, key)[0]
            rows.append({"epochs": epochs,
                         "lr": candidate.meta["learning_rate"],
                         "metric": value,
                         "delta": value - base})
    return {"parent": base, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="A,B")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args(argv)

    report = {}
    for key in [item.strip() for item in args.datasets.split(",") if item.strip()]:
        report[key] = {}
        for shape in ("key", "claim"):
            trace = replay(key, args.rounds, shape)
            report[key][shape] = trace
            used = sorted({item["hypothesis"] for item in trace
                           if item["hypothesis"] != "(parent)"})
            print("[%s/%s] final=%.6f hypotheses_used=%d %s"
                  % (key, shape, trace[-1]["metric"], len(used), used))
        if args.sweep:
            report[key]["sweep"] = first_round_sweep(key)
            for row in report[key]["sweep"]["rows"]:
                print("   epochs=%-4d lr=%-8s metric=%.6f  delta=%+.6f"
                      % (row["epochs"], row["lr"], row["metric"], row["delta"]))
    out = ROOT / "art" / "probe_ab_root_cause.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
