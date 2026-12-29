"""Reads what a caller says and turns it into the fields of the call form.

Two readers give the same result:
  * rule_based_parse(): keyword and number matching, always available
  * llm_parse(): uses Claude if ANTHROPIC_API_KEY is set; falls back to the rule-based reader on any failure.

The fields are only what a caller can know: age, awake, breathing, chest pain, bleeding, other warning signs.
"""
import json
import os
import re

DEFAULTS = {"age": None, "conscious": 1, "breathing_normal": 1, "chest_pain": 0, "bleeding_level": 0, "signs": []}

SIGN_WORDS = {
    "stroke_signs": r"stroke|face (is )?droop|slurred|one side (is )?(weak|numb)|weak on one side|falij",
    "seizure": r"seizure|convuls|\bfits?\b(?! in)|mirgi",
    "severe_allergy": r"allergic|anaphyla|swollen (tongue|throat|face)|bee sting",
    "poisoning": r"poison|overdose|swallowed|drank (bleach|acid)|zeher",
    "major_injury": r"road accident|car accident|car crash|hit by|run over|fell from|gunshot|\bshot\b|stabb|amputat|crushed",
    "pregnant": r"pregnan|labou?r pain|water broke|haamla",
}


def _num(pattern, text, cast=int):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def rule_based_parse(text: str) -> dict:
    t = text.lower()
    out = dict(DEFAULTS, signs=[k for k, words in SIGN_WORDS.items() if re.search(words, t)])
    age = _num(r"(\d{1,3})\s*[- ]?\s*(?:years?|yrs?|yo|y/o|saal)", t) or _num(r"(?:age|aged)\s*(\d{1,3})", t)
    if age and 0 < age <= 110:
        out["age"] = age
    if re.search(r"unconscious|unresponsive|fainted|collapsed|not responding|passed out|behosh|not awake", t):
        out["conscious"] = 0
    if re.search(r"not breathing|can'?t breathe|cannot breathe|struggling to breathe|gasping|short of breath|"
                 r"difficulty breathing|trouble breathing|breathless|choking", t):
        out["breathing_normal"] = 0
    if re.search(r"chest (pain|tightness)|heart attack|seene mein dard", t):
        out["chest_pain"] = 1
    if re.search(r"heavy bleeding|bleeding (badly|heavily|a lot)|a lot of blood|severe bleeding|"
                 r"lots? of blood|bleeding profusely|bleeding won'?t stop|bleeding heavily", t):
        out["bleeding_level"] = 2
    elif re.search(r"bleed|blood|cut |wound|khoon", t):
        out["bleeding_level"] = 1
    return out


def llm_parse(text: str) -> tuple[dict, str]:
    """Return (fields, source). Uses Claude if a key is configured."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return rule_based_parse(text), "built-in reader"
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        prompt = (
            "Read this emergency call. Reply with ONLY a JSON object with keys: age (number or null), "
            "conscious (1 awake / 0 unconscious), breathing_normal (1/0), chest_pain (1/0), "
            "bleeding_level (0 none, 1 minor, 2 heavy), signs (a list with any of "
            + ", ".join(SIGN_WORDS) + "). If something is not mentioned use: "
            + json.dumps(DEFAULTS) + "\n\nCall: " + text
        )
        msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=300,
                                     messages=[{"role": "user", "content": prompt}])
        raw = msg.content[0].text
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        out = dict(DEFAULTS)
        out.update({k: data[k] for k in DEFAULTS if k in data})
        out["signs"] = [x for x in out["signs"] or [] if x in SIGN_WORDS]
        return out, "Claude"
    except Exception:  # network, key or format problems -> use the built-in reader
        return rule_based_parse(text), "built-in reader"
