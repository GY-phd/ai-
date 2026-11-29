# -*- coding: utf-8 -*-
"""Does the platform's **own** loader score a transformed checkpoint correctly?

The question
------------
Profile A's winning recipe - ``the-scale-is-swamping-the-signal`` -
compresses every column with ``log1p`` before the network sees it.  The
candidate declares that in ``meta["feature_transform"]``, and the
project's own loader honours it.

But the platform does **not** necessarily score the candidate with the
project's loader.  It scores the hidden test set with **its own**
reference loader - the ``baselines/model.py`` that ships in the data
package.  And that reference loader's ``normalized()`` is::

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10, 10)

There is **no transform** in it.  So a checkpoint whose weights were
fitted in the compressed space would be scored in the raw space by the
reference loader, and the hidden score would be meaningless.

This script settles it by scoring one and the same checkpoint file with
**both** loaders:

* the project's transform-aware loader (``contest_baselines.model``);
* the platform's reference loader (``baselines/model.py`` from the data
  package), imported by path so it is the *shipped* file, not a copy.

Run:

    python tools/check_transform_compat.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from contest_baselines.metrics import macro_f1  # noqa: E402
from contest_baselines.model import Model  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_a_drift import PACKAGE, load_batches, train_slice  # noqa: E402

REFERENCE = PACKAGE / "baselines" / "model.py"


def load_reference(path):
    """Import the platform's own ``model.py`` by path."""
    spec = importlib.util.spec_from_file_location("platform_reference_model",
                                                  REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def main():
    batches = load_batches()
    train = train_slice(batches)
    b02 = next((x, y) for name, x, y in batches if name == "b02")

    reference_model = load_reference(REFERENCE)
    scratch = ROOT / "art" / "_transform_compat"
    scratch.mkdir(parents=True, exist_ok=True)

    print("reference loader: %s" % REFERENCE)
    print()

    for label, transform in (("raw (no transform)", None),
                             ("slog (log1p)", "slog")):
        model = Model.load(PACKAGE / "checkpoint.npz")
        if transform:
            model.set_feature_transform(transform, train["x"])
        model.fit(train["x"], train["y"], 60)

        path = scratch / ("candidate_%s.npz" % label.split()[0])
        if path.exists():
            path.unlink()
        model.save(path)

        ours = macro_f1(b02[1], model.predict(b02[0]).argmax(axis=1))

        # The platform's loader, on the very same file.
        reference = reference_model.load(path)
        theirs = macro_f1(b02[1], reference.predict(b02[0]).argmax(axis=1))

        # And the raw parent, so the numbers have a reference point.
        raw = macro_f1(b02[1],
                       Model.load(PACKAGE / "checkpoint.npz")
                       .predict(b02[0]).argmax(axis=1))

        print("=== %s ===" % label)
        print("  parent                              b02 macro_f1 = %.6f" % raw)
        print("  project loader (transform-aware)    b02 macro_f1 = %.6f" % ours)
        print("  platform reference loader           b02 macro_f1 = %.6f" % theirs)
        print("  gap (project - platform)            %+.6f" % (ours - theirs))
        print("  declared feature_transform: %r"
              % reference.meta.get("feature_transform"))
        print()

    print("the gap is the number of Macro-F1 the hidden score would lose if")
    print("the platform's reference loader ignores the declared transform.")


if __name__ == "__main__":
    main()
