"""Fuzzy logic: how strongly should a waiting patient be moved up the queue?

Waiting time has no sharp edge between "fine" and "too long", so it is described with overlapping fuzzy
sets. The rules are combined with min (AND) and max (OR) and turned back into one number, the centroid.

    IF urgency is low    AND wait is short    THEN priority is routine      ... and so on, see RULES
"""


def triangle(x, a, b, c):
    """Membership 0-1 of x in a triangle from a to c with its peak at b. a == b or b == c gives a shoulder."""
    if x < a or x > c:
        return 0.0
    if x < b:
        return (x - a) / (b - a)
    return 1.0 if x == b or b == c else (c - x) / (c - b)


# Waiting time as a share of the limit for that urgency (1.0 = the limit is reached, capped at 2).
WAIT = {"short": (0.0, 0.0, 0.75), "long": (0.25, 1.0, 1.75), "overdue": (1.0, 2.0, 2.0)}
PRIORITY = {"routine": (0, 0, 35), "raised": (20, 45, 70), "urgent": (55, 75, 95), "immediate": (85, 100, 100)}
RULES = {
    ("Low", "short"): "routine", ("Low", "long"): "raised", ("Low", "overdue"): "urgent",
    ("Medium", "short"): "raised", ("Medium", "long"): "urgent", ("Medium", "overdue"): "immediate",
    ("High", "short"): "urgent", ("High", "long"): "immediate", ("High", "overdue"): "immediate",
}


def priority(urgency_name, wait_share):
    """Queue priority 0-100 from the urgency and the share of the waiting limit already used."""
    x = min(max(wait_share, 0.0), 2.0)
    strength = {}
    for (level, wait), out in RULES.items():
        if level == urgency_name:
            strength[out] = max(strength.get(out, 0.0), triangle(x, *WAIT[wait]))
    top = bottom = 0.0
    for y in range(101):
        m = max(min(s, triangle(y, *PRIORITY[out])) for out, s in strength.items())
        top += y * m
        bottom += m
    return top / bottom
