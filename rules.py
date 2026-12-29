"""The triage knowledge base and its inference engine.

Knowledge is kept as if-then rules over simple facts (propositional logic). Two ways to reason with it:
  * forward_chain():  start from the observed facts and apply rules until nothing new follows
  * backward_chain(): start from a goal ("urgency_high") and look for a proof of it

Limits for heart rate, breathing rate and blood pressure depend on the patient's age. They are set by
hand from commonly taught ranges and have not been clinically validated.
"""

# From this age up to the next row: heart rate and breathing rate as
# (danger below, normal from, normal to, danger above), and the heart rate that counts as unstable when bleeding.
AGE_LIMITS = [
    (0, "baby", (85, 100, 180, 200), (22, 30, 53, 65), 190),
    (1, "toddler", (75, 95, 145, 185), (18, 22, 37, 50), 165),
    (3, "young child", (65, 80, 125, 165), (15, 20, 28, 40), 145),
    (6, "child", (55, 70, 120, 150), (12, 18, 25, 35), 130),
    (12, "teenager", (45, 55, 110, 140), (9, 12, 20, 28), 120),
    (16, "adult", (40, 50, 100, 130), (9, 12, 20, 24), 110),
]

# Other warning signs that can be ticked: fact -> text
SIGNS = {
    "stroke_signs": "Signs of a stroke",
    "seizure": "Seizure",
    "severe_allergy": "Severe allergic reaction",
    "poisoning": "Poisoning or overdose",
    "major_injury": "Major injury",
    "pregnant": "Pregnant",
}
ALERTNESS = ["Alert", "Confused", "Responds to voice", "Responds to pain", "Unresponsive"]

# (premises, conclusion). All premises must be known for the conclusion to follow.
RULES = [
    ({"unconscious"}, "life_threat"),
    ({"not_alert"}, "life_threat"),
    ({"breathing_abnormal"}, "breathing_failure"),
    ({"oxygen_very_low"}, "breathing_failure"),
    ({"breathing_rate_danger"}, "breathing_failure"),
    ({"breathing_failure"}, "life_threat"),
    ({"pressure_very_low"}, "circulation_failure"),
    ({"heart_rate_danger"}, "circulation_failure"),
    ({"heavy_bleeding"}, "circulation_failure"),
    ({"bleeding", "unstable"}, "circulation_failure"),
    ({"circulation_failure"}, "life_threat"),
    ({"pressure_very_high"}, "life_threat"),
    ({"temperature_danger"}, "life_threat"),
    ({"chest_pain", "age_40_or_over"}, "possible_heart_attack"),
    ({"chest_pain", "abnormal_vital"}, "possible_heart_attack"),
    ({"possible_heart_attack"}, "life_threat"),
    ({"stroke_signs"}, "life_threat"),
    ({"seizure"}, "life_threat"),
    ({"severe_allergy"}, "life_threat"),
    ({"poisoning"}, "life_threat"),
    ({"major_injury"}, "life_threat"),
    ({"pregnant", "bleeding"}, "life_threat"),
    ({"life_threat"}, "urgency_high"),
    ({"oxygen_low"}, "abnormal_vital"),
    ({"pressure_borderline"}, "abnormal_vital"),
    ({"heart_rate_abnormal"}, "abnormal_vital"),
    ({"breathing_rate_abnormal"}, "abnormal_vital"),
    ({"high_fever"}, "abnormal_vital"),
    ({"abnormal_vital"}, "warning_sign"),
    ({"fever", "very_young_or_old"}, "warning_sign"),
    ({"bleeding"}, "warning_sign"),
    ({"chest_pain"}, "warning_sign"),
    ({"severe_pain"}, "warning_sign"),
    ({"pregnant"}, "warning_sign"),
    ({"warning_sign"}, "urgency_medium"),
    # A worried member of staff raises the urgency by one level.
    ({"staff_concern"}, "urgency_medium"),
    ({"staff_concern", "warning_sign"}, "life_threat"),
]


def forward_chain(facts, rules=RULES):
    """Everything that follows from the facts. Returns (all known facts, steps used in order)."""
    known, steps, changed = set(facts), [], True
    while changed:
        changed = False
        for premises, conclusion in rules:
            if conclusion not in known and premises <= known:
                known.add(conclusion)
                steps.append((sorted(premises), conclusion))
                changed = True
    return known, steps


def backward_chain(goal, facts, rules=RULES, _trying=()):
    """A proof of the goal as a list of steps, or None if it cannot be proven from the facts."""
    if goal in facts:
        return []
    if goal in _trying:                 # going round in circles
        return None
    for premises, conclusion in rules:
        if conclusion != goal:
            continue
        proof = []
        for p in sorted(premises):
            sub = backward_chain(p, facts, rules, _trying + (goal,))
            if sub is None:
                break
            proof += [step for step in sub if step not in proof]
        else:
            return proof + [(sorted(premises), goal)]
    return None


def infer(facts):
    """Urgency (0-2) from observed facts {fact: text}, the reasons for it and the proof."""
    known, _ = forward_chain(facts)
    level = 2 if "urgency_high" in known else 1 if "urgency_medium" in known else 0
    if level == 0:
        return 0, [], []
    goal = "urgency_high" if level == 2 else "urgency_medium"
    # A fact is a reason if it takes part in some way of reaching the goal.
    useful = _supporting(goal, known)
    return level, [text for fact, text in facts.items() if fact in useful and text], backward_chain(goal, set(facts))


def _supporting(goal, known):
    """All known facts that some applied rule uses on the way to the goal."""
    found, todo = set(), [goal]
    while todo:
        g = todo.pop()
        for premises, conclusion in RULES:
            if conclusion == g and premises <= known:
                todo += [p for p in premises if p not in found]
                found |= premises
    return found


def readable(step):
    premises, conclusion = step
    words = " and ".join(p.replace("_", " ") for p in premises)
    return f"IF {words} THEN {conclusion.replace('_', ' ')}"


# --------------------------------------------------------------------------- from measurements to facts
def limits_for(age):
    """The limits for this age as a dict."""
    _, group, hr, rr, unstable_hr = [row for row in AGE_LIMITS if age >= row[0]][-1]
    low = 90 if age >= 10 else 70 + 2 * age         # lowest safe systolic pressure
    return {"group": group, "hr": hr, "rr": rr, "unstable_hr": unstable_hr, "sbp_danger": low,
            "sbp_low": low + (10 if age >= 1 else 5)}


def _common_facts(f):
    facts = {s: SIGNS[s] for s in f.get("signs", ())}
    if f.get("concern"):
        facts["staff_concern"] = f"Staff concern: {f['concern']}"
    if f["age"] >= 40:
        facts["age_40_or_over"] = ""
    if f["age"] <= 5 or f["age"] >= 65:
        facts["very_young_or_old"] = ""
    return facts


def call_facts(f):
    """Facts from what the caller says."""
    facts = _common_facts(f)
    if not f["conscious"]:
        facts["unconscious"] = "Patient is unconscious"
    if not f["breathing_normal"]:
        facts["breathing_abnormal"] = "Not breathing normally"
    if f["bleeding_level"] >= 2:
        facts["heavy_bleeding"] = "Heavy bleeding"
    if f["bleeding_level"] >= 1:
        facts["bleeding"] = "Minor bleeding" if f["bleeding_level"] == 1 else ""
    if f["chest_pain"]:
        facts["chest_pain"] = "Chest pain at age 40 or over" if f["age"] >= 40 else "Chest pain (under 40)"
    return facts


def vitals_facts(f):
    """Facts from the measured vitals. Limits depend on age."""
    facts, lim = _common_facts(f), limits_for(f["age"])
    hr, sbp, spo2, temp, rr = f["heart_rate"], f["systolic_bp"], f["spo2"], f["temp_c"], f.get("resp_rate")
    who = f"for {'an' if lim['group'] == 'adult' else 'a'} {lim['group']}"

    if not f["conscious"]:
        facts["unconscious"] = "Unconscious"
    elif f.get("alertness", "Alert") != "Alert":
        facts["not_alert"] = f"Not fully alert: {f['alertness'].lower()}"

    if spo2 < 90:
        facts["oxygen_very_low"] = f"Oxygen {spo2:g}% (below 90)"
    elif spo2 < 95:
        facts["oxygen_low"] = f"Low oxygen {spo2:g}%"

    if sbp < lim["sbp_danger"]:
        facts["pressure_very_low"] = f"Blood pressure {sbp:g} (below {lim['sbp_danger']} {who})"
    elif sbp >= 180:
        facts["pressure_very_high"] = f"Blood pressure {sbp:g} (180 or above)"
    elif sbp < lim["sbp_low"] or sbp >= 140:
        facts["pressure_borderline"] = f"Borderline blood pressure {sbp:g} {who}"

    for value, (danger_lo, lo, hi, danger_hi), name, key in (
            (hr, lim["hr"], "Heart rate", "heart_rate"), (rr, lim["rr"], "Breathing rate", "breathing_rate")):
        if value is None:
            continue
        if value < danger_lo or value > danger_hi:
            facts[f"{key}_danger"] = f"{name} {value:g} (outside {danger_lo}-{danger_hi} {who})"
        elif value < lo or value > hi:
            facts[f"{key}_abnormal"] = f"{name} {value:g} (normal is {lo}-{hi} {who})"

    if temp >= 40.0 or temp < 35.0:
        facts["temperature_danger"] = f"Temperature {temp:g} \u00b0C (outside 35-40)"
    elif temp >= 38.5:
        facts["high_fever"] = f"High fever {temp:g} \u00b0C"
    if temp >= 38.0:
        facts["fever"] = "Fever in a young child or older adult"

    if f["bleeding"]:
        facts["bleeding"] = "Bleeding"
    if sbp < lim["sbp_low"] or hr > lim["unstable_hr"] or not f["conscious"]:
        facts["unstable"] = "Unstable blood pressure, heart rate or consciousness"
    if f["chest_pain"]:
        facts["chest_pain"] = "Chest pain at age 40 or over" if f["age"] >= 40 else "Chest pain (under 40)"
    if f.get("pain", 0) >= 8:
        facts["severe_pain"] = f"Severe pain ({f['pain']} of 10)"
    return facts
