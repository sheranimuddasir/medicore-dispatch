"""Patient flow: how patients move through the ER and how long they stay.

States: Triage -> Waiting -> Consultation -> Treatment -> Billing -> Discharged
        (+ Admitted as an absorbing state for serious cases)
Discharged and Admitted are absorbing. We compute:
  - n-step state distribution
  - expected number of steps to absorption (fundamental matrix)
  - absorption probabilities (discharged vs admitted)
  - simulation (Monte Carlo) to check the maths
"""
import random

import numpy as np

STATES = ["Triage", "Waiting", "Consultation", "Treatment", "Billing", "Discharged", "Admitted"]
IDX = {s: i for i, s in enumerate(STATES)}

# Each row sums to 1.
P = np.array([
    # Tri  Wai  Con  Tre  Bil  Dis  Adm
    [0.00, 0.85, 0.15, 0.00, 0.00, 0.00, 0.00],  # Triage
    [0.00, 0.30, 0.70, 0.00, 0.00, 0.00, 0.00],  # Waiting (queue may stall)
    [0.00, 0.05, 0.05, 0.55, 0.20, 0.05, 0.10],  # Consultation
    [0.00, 0.00, 0.00, 0.15, 0.55, 0.00, 0.30],  # Treatment
    [0.00, 0.00, 0.00, 0.00, 0.10, 0.90, 0.00],  # Billing
    [0.00, 0.00, 0.00, 0.00, 0.00, 1.00, 0.00],  # Discharged (absorbing)
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00],  # Admitted (absorbing)
])
STEP_MINUTES = 15  # one transition = 15 minutes


def check_rows():
    return np.allclose(P.sum(axis=1), 1.0)


def n_step_distribution(start="Triage", n=10):
    v = np.zeros(len(STATES))
    v[IDX[start]] = 1.0
    return v @ np.linalg.matrix_power(P, n)


def absorbing_analysis():
    """Return expected steps to absorption and absorption probabilities per transient state."""
    transient = [i for i, s in enumerate(STATES) if s not in ("Discharged", "Admitted")]
    absorbing = [IDX["Discharged"], IDX["Admitted"]]
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, absorbing)]
    N = np.linalg.inv(np.eye(len(transient)) - Q)  # fundamental matrix
    steps = N.sum(axis=1)
    B = N @ R
    names = [STATES[i] for i in transient]
    return {
        "names": names,
        "expected_steps": dict(zip(names, steps)),
        "expected_minutes": dict(zip(names, steps * STEP_MINUTES)),
        "absorb_probs": {n: {"Discharged": B[k, 0], "Admitted": B[k, 1]} for k, n in enumerate(names)},
    }


def simulate(n_patients=5000, start="Triage", seed=42):
    rng = random.Random(seed)
    total_steps, outcomes = 0, {"Discharged": 0, "Admitted": 0}
    for _ in range(n_patients):
        s = IDX[start]
        steps = 0
        while STATES[s] not in outcomes:
            s = rng.choices(range(len(STATES)), weights=P[s])[0]
            steps += 1
        total_steps += steps
        outcomes[STATES[s]] += 1
    return {
        "avg_steps": total_steps / n_patients,
        "avg_minutes": total_steps / n_patients * STEP_MINUTES,
        "discharged_pct": outcomes["Discharged"] / n_patients,
        "admitted_pct": outcomes["Admitted"] / n_patients,
    }
