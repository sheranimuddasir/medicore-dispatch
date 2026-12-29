"""Synthetic data (no real patient data is used anywhere).

Each row is a past emergency: where it happened, what the caller reported, the vitals the
paramedics measured, how long the ambulance took, and the urgency given by the triage rules.
Used to train the triage trees, the response-time estimate and the station planner.
"""
import numpy as np
import pandas as pd

import rules
import triage
from city import NODES, nodes_of_kind

AREAS = [n for n, (_, _, k) in NODES.items() if k == "area"]
URGENCY = {0: "Low", 1: "Medium", 2: "High"}


def make_incidents(n=4000, seed=7):
    rng = np.random.default_rng(seed)

    # hotspots: some areas have more incidents (industrial zone, highway)
    weights = {a: 1.0 for a in AREAS}
    weights["Industrial Zone"] = 2.5
    weights["Highway Junction"] = 2.2
    weights["University"] = 1.6
    p = np.array([weights[a] for a in AREAS]); p /= p.sum()
    area = rng.choice(AREAS, n, p=p)

    # How sick the patient really is (hidden). Most calls are not life-threatening.
    sick = rng.choice(3, n, p=[0.67, 0.25, 0.08])

    def pick(low, med, high):
        return np.select([sick == 0, sick == 1, sick == 2], [low, med, high])

    age = np.clip(rng.normal(pick(38, 50, 58), pick(18, 19, 20)), 1, 95).round().astype(int)
    heart_rate = np.clip(rng.normal(pick(76, 94, 108), pick(9, 14, 26)), 30, 190).round().astype(int)
    systolic_bp = np.clip(rng.normal(pick(120, 124, 112), pick(9, 18, 32)), 60, 220).round().astype(int)
    spo2 = np.clip(rng.normal(pick(97.5, 95.0, 91.0), pick(1.1, 2.0, 4.5)), 70, 100).round().astype(int)
    temp_c = np.clip(rng.normal(pick(36.8, 37.6, 38.0), pick(0.35, 0.8, 1.3)), 34, 41.5).round(1)
    # Children normally have a faster heart and lower blood pressure: shift their values to their age.
    lim = [rules.limits_for(a) for a in age]
    heart_rate = heart_rate + np.array([round((x["hr"][1] + x["hr"][2]) / 2 - 75) for x in lim])
    systolic_bp = systolic_bp + np.array([x["sbp_low"] - 100 for x in lim])
    extra = np.random.default_rng(seed + 1)
    middle, half = (np.array([(x["rr"][2] + s * x["rr"][1]) / 2 for x in lim]) for s in (1, -1))
    resp_rate = extra.normal(middle + half * pick(0.0, 0.7, 1.6), half * pick(0.3, 0.5, 0.9))
    resp_rate = np.clip(resp_rate, 4, 80).round().astype(int)
    chest_pain = (rng.random(n) < pick(0.03, 0.12, 0.28)).astype(int)
    conscious = (rng.random(n) < pick(1.0, 0.995, 0.82)).astype(int)
    breathing_normal = (rng.random(n) < pick(0.995, 0.96, 0.70)).astype(int)
    breathing_normal[(spo2 < 92) & (rng.random(n) < 0.5)] = 0   # low oxygen is often visible as laboured breathing
    alert = ((extra.random(n) < pick(0.998, 0.98, 0.80)) & (conscious == 1)).astype(int)
    has_bleed = rng.random(n) < pick(0.03, 0.12, 0.28)
    heavy = rng.random(n) < pick(0.05, 0.15, 0.55)
    bleeding_level = np.where(has_bleed, np.where(heavy, 2, 1), 0).astype(int)
    bleeding = (bleeding_level > 0).astype(int)
    hour = rng.integers(0, 24, n)
    traffic = np.clip(rng.normal(0.5, 0.25, n), 0, 1).round(2)  # 0 free .. 1 jammed

    df = pd.DataFrame({
        "age": age, "conscious": conscious, "breathing_normal": breathing_normal,
        "chest_pain": chest_pain, "bleeding_level": bleeding_level, "bleeding": bleeding,
        "heart_rate": heart_rate, "systolic_bp": systolic_bp, "spo2": spo2, "temp_c": temp_c,
        "resp_rate": resp_rate, "alert": alert,
        "alertness": np.where(alert == 1, "Alert", "Confused"),
    })
    # urgency labels come from the written triage rules
    df["call_urgency"] = [triage.call_rules(r)[0] for r in df.to_dict("records")]
    df["urgency"] = [triage.vitals_rules(r)[0] for r in df.to_dict("records")]

    # location in km (loosely tied to area coords)
    xs = np.array([NODES[a][0] for a in area]) + rng.normal(0, 0.6, n)
    ys = np.array([NODES[a][1] for a in area]) + rng.normal(0, 0.6, n)
    stations = np.array([[NODES[st][0], NODES[st][1]] for st in nodes_of_kind("station")])
    pts = np.column_stack([xs, ys])
    dist = np.sqrt(((pts[:, None, :] - stations[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    resp = 2.0 + 1.6 * dist * (1 + 0.9 * traffic) - 0.9 * df["urgency"].values + rng.normal(0, 0.8, n)

    df["area"] = area
    df["x_km"], df["y_km"] = xs.round(2), ys.round(2)
    df["hour"], df["traffic"] = hour, traffic
    df["dist_station_km"] = dist.round(2)
    df["response_min"] = np.clip(resp, 2, None).round(1)
    return df
