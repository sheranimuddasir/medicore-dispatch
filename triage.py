"""Triage: how urgent is this patient?

Two stages, like a real emergency service:
  Stage 1 - at the call: only what a caller can tell us (awake, breathing, chest pain, bleeding, age).
  Stage 2 - on scene: vitals measured by the paramedics (oxygen, blood pressure, heart rate, temperature).

The written rules in rules.py decide the rating. Models trained on past cases (ml.py) give a second
opinion next to it, but never change it.
"""
import numpy as np
import pandas as pd

import rules

URGENCY_NAMES = ["Low", "Medium", "High"]
CALL_FEATURES = ["age", "conscious", "breathing_normal", "chest_pain", "bleeding_level"]
VITALS_FEATURES = ["age", "heart_rate", "systolic_bp", "spo2", "temp_c", "resp_rate", "chest_pain", "bleeding",
                   "conscious", "alert"]
BLEEDING_LEVELS = ["None", "Minor", "Heavy"]


def call_rules(f):
    """Urgency from what the caller says. Returns (urgency 0-2, list of reasons)."""
    level, reasons, _ = rules.infer(rules.call_facts(f))
    return level, reasons or ["No warning signs reported"]


def vitals_rules(f):
    """Urgency from the measured vitals, with limits for the patient's age. Returns (urgency 0-2, reasons)."""
    level, reasons, _ = rules.infer(rules.vitals_facts(f))
    return level, reasons or [f"All vitals normal for {'an' if f['age'] >= 16 else 'a'} "
                              f"{rules.limits_for(f['age'])['group']}"]


def _rate(facts_of, rule_fn, f, models, X):
    level, reasons = rule_fn(f)
    _, _, proof = rules.infer(facts_of(f))
    opinions = {name: int(m.predict(X)[0]) for name, m in models.items()}
    counts = np.bincount(list(opinions.values()), minlength=3)
    return {"urgency": level, "reasons": reasons, "proof": [rules.readable(step) for step in proof],
            "opinions": opinions, "majority": int(counts.argmax()), "agree": int(counts[level])}


def rate_call(models, f):
    """Stage 1: urgency from the call. `models` {name: model} give the second opinion."""
    X = pd.DataFrame([{k: int(f[k]) for k in CALL_FEATURES}])[CALL_FEATURES]
    return _rate(rules.call_facts, call_rules, f, models, X)


def rate_vitals(models, f):
    """Stage 2: urgency from the measured vitals. `models` {name: model} give the second opinion."""
    row = dict(f, alert=int(f.get("alertness", "Alert") == "Alert" and f["conscious"]))
    X = pd.DataFrame([{k: row[k] for k in VITALS_FEATURES}])[VITALS_FEATURES]
    return _rate(rules.vitals_facts, vitals_rules, f, models, X)
