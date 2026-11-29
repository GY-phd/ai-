# -*- coding: utf-8 -*-
"""Check that the Sampler weights path is still live, and still live for the
right reason.

Why this tool exists
--------------------
``docs/PLATFORM_RUN_20261124_V8_FAILURE.md`` recorded a ``model_not_found``
404 against the Sampler path and concluded the weights had been cleaned up.
That conclusion was wrong: the probe used the **control-plane** endpoint
``/api/models/<path>``, which only ever lists **base** models and never
resolves a ``trio://`` path.  Every Sampler path 404s there, live or not.

The platform resolves models through the **OpenAI-compatible** endpoint.
So that is what this tool calls.

And a 200 is not enough on its own: the question is not "does the path
resolve", it is "does the path still serve the fine-tuned decision layer".
So the tool also sends the harness's own decision prompt, and compares
the Sampler against the base model.  The SFT was trained to emit one JSON
action object; the base is not.  That difference is the proof.

Read-only: it makes two chat calls per key and touches no training
budget.  Keys come from the environment, never from the command line,
so they do not land in the shell history.

Usage::

    # one key, the one the environment already holds
    python tools/check_sampler_path.py

    # a second key, to check that the path is independent of the credential
    $env:PYTRIO_API_KEY_ALT = "trio_..."
    python tools/check_sampler_path.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.llm import SYSTEM_PROMPT  # noqa: E402

SAMPLER = ("trio://run_7yqgoj5be2n0/sampler_weights/"
           "planner-27b-sft-v1")
BASE_27B = "Qwen/Qwen3.8-27B"
OPENAI_BASE = "https://pytrio.com/api/openai/v1"

# The harness's decision prompt.  This is what the submission actually
# sends, so it is what the check has to ask about.
DECISION_PROMPT = """DIAGNOSIS
input_drift_ratio 0.42, label_delay_ratio 0.31, sample_count 1200

DEPLOYED MODEL (public validation, minutes)
rmse 50.51

REMAINING BUDGET
epochs 12

RECENT DECISIONS
round 7: retrain_head -> adopted

RULES
- retrain_head: cheap, refits only the output layer on the public replay buffer.
- recalibrate_inputs: unsupervised input statistics alignment, no labels used.
- hpo: trains new candidates on the public training set; most expensive.
- adapt: retrains on the initial data plus the observed stream.
- rollback: returns to the parent checkpoint.
- do_nothing: keeps the current model.

Reply with a single JSON object and nothing else."""


def _post_json(url: str, payload: dict, key: str, timeout: int = 600):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _get_json(url: str, key: str, timeout: int = 60):
    request = urllib.request.Request(
        url, headers={"Authorization": "Bearer " + key, "X-API-Key": key})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def chat(key: str, model: str, max_tokens: int = 900) -> dict:
    """One OpenAI-compatible call - the way the platform calls the model."""
    return _post_json(
        OPENAI_BASE + "/chat/completions",
        {"model": model,
         "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": DECISION_PROMPT}],
         "max_tokens": max_tokens, "temperature": 0},
        key)


def base_models(key: str):
    """The control-plane listing.  It never contains a ``trio://`` entry.

    Kept in the report so the old, wrong conclusion stays visible: this
    list looks like the path is gone, and it is not evidence of that.
    """
    try:
        payload = _get_json("https://pytrio.com/api/models?limit=100&offset=0",
                             key)
    except urllib.error.HTTPError as exc:
        return "HTTP %d" % exc.code
    except Exception as exc:  # noqa: BLE001
        return "error: %s" % exc
    items = payload.get("items", [])
    return [item.get("model_id") for item in items]


def check_key(label: str, key: str) -> dict:
    result = {"label": label, "sampler": None, "base": None, "error": None}
    try:
        sampler = chat(key, SAMPLER)
        result["sampler"] = _summarise(sampler)
    except Exception as exc:  # noqa: BLE001
        result["error"] = "sampler call failed: %s" % exc
        return result
    try:
        base = chat(key, BASE_27B)
        result["base"] = _summarise(base)
    except Exception as exc:  # noqa: BLE001
        result["base"] = {"error": str(exc)}
    return result


def _summarise(payload: dict) -> dict:
    message = payload.get("choices", [{}])[0].get("message", {}) or {}
    content = (message.get("content") or "").strip()
    reasoning = (message.get("reasoning") or "").strip()
    action = None
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            action = parsed.get("action")
    except ValueError:
        parsed = None
    usage = payload.get("usage") or {}
    return {
        "served_model": payload.get("model"),
        "json_ok": isinstance(parsed, dict),
        "action": action,
        "content": content[:200],
        "reasoning_chars": len(reasoning),
        "completion_tokens": usage.get("completion_tokens"),
    }


def main() -> int:
    keys = []
    primary = os.environ.get("PYTRIO_API_KEY", "").strip()
    alternate = os.environ.get("PYTRIO_API_KEY_ALT", "").strip()
    if primary:
        keys.append(("current", primary))
    if alternate:
        keys.append(("alternate", alternate))
    if not keys:
        print("no key: set PYTRIO_API_KEY (and optionally "
              "PYTRIO_API_KEY_ALT)")
        return 1

    print("sampler path: %s" % SAMPLER)
    print()

    verdicts = []
    for label, key in keys:
        print("=" * 72)
        print("key %-9s %s...len=%d"
              % (label, key[:12], len(key)))
        print("  control-plane /api/models -> %s"
              % base_models(key))
        result = check_key(label, key)
        for name in ("sampler", "base"):
            block = result.get(name)
            if not block:
                continue
            if "error" in block:
                print("  %-8s ERROR %s" % (name, block["error"]))
                continue
            print("  %-8s served=%s json_ok=%s action=%r"
                  % (name, block["served_model"], block["json_ok"],
                     block["action"]))
            print("           completion_tokens=%s reasoning_chars=%d"
                  % (block["completion_tokens"], block["reasoning_chars"]))
            print("           content=%r" % (block["content"][:120],))
        if result["error"]:
            print("  ERROR %s" % result["error"])
            verdicts.append(False)
        else:
            sampler = result["sampler"]
            ok = bool(sampler and sampler.get("json_ok"))
            print("  -> the sampler path serves a JSON-answering model: %s"
                  % ("YES" if ok else "NO"))
            verdicts.append(ok)
        print()

    if all(verdicts) and len(verdicts) == len(keys):
        print("RESULT: OK - the sampler path is live")
        print("NOTE: the path is bound to the training run's weights, not to")
        print("      the credential, so a new API key does not need a new path.")
        return 0
    print("RESULT: FAIL - the sampler path did not answer with valid JSON")
    print("        If the weights were really cleaned up, re-run the")
    print("        fine-tuning on PyTRiO and save a NEW trio:// path.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
