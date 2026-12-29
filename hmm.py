"""Hidden Markov model: is the patient getting worse?

The true condition cannot be seen, only the signs measured each time the vitals are taken. The Viterbi
algorithm finds the most likely course of the hidden condition behind the whole series, so one odd
reading matters less than a run of bad ones. The probabilities are set by hand, not learned.
"""
STATES = ["Stable", "Unstable", "Critical"]
START = [0.6, 0.3, 0.1]
NEXT = [[0.80, 0.17, 0.03],     # from Stable
        [0.20, 0.55, 0.25],     # from Unstable
        [0.05, 0.25, 0.70]]     # from Critical
SEEN = [[0.78, 0.18, 0.04],     # chance that a Stable patient shows Low, Medium, High signs
        [0.15, 0.60, 0.25],
        [0.02, 0.18, 0.80]]


def viterbi(ratings):
    """The most likely hidden conditions for a series of ratings (0-2), one per reading."""
    if not ratings:
        return []
    best = [START[s] * SEEN[s][ratings[0]] for s in range(3)]
    back = []
    for r in ratings[1:]:
        came = [max(range(3), key=lambda p: best[p] * NEXT[p][s]) for s in range(3)]
        best = [best[came[s]] * NEXT[came[s]][s] * SEEN[s][r] for s in range(3)]
        total = sum(best)
        best = [b / total for b in best]        # keep the numbers from getting too small
        back.append(came)
    s = max(range(3), key=lambda k: best[k])
    path = [s]
    for came in reversed(back):
        s = came[s]
        path.append(s)
    return [STATES[k] for k in reversed(path)]
