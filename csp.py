"""Bed assignment: give each patient a bed and a matching doctor with no clashes.

Variables : patients (each needs one bed and one doctor)
Domains   : (bed, doctor) pairs filtered by unary constraints
Constraints:
  1. one patient per bed, one patient per doctor (all-different)
  2. ICU-needing patients must get an ICU bed
  3. patient's required specialty must match the doctor's specialty
     (or the doctor is a 'General' doctor and patient severity <= 2)

Solver: backtracking with MRV (minimum remaining values) + forward checking.
Stats are returned so plain backtracking vs MRV+FC can be compared.
"""
import time
from dataclasses import dataclass


@dataclass
class CSPResult:
    solved: bool
    assignment: dict
    backtracks: int
    nodes: int
    runtime_ms: float
    strategy: str


BEDS = {
    "ICU-1": "ICU", "ICU-2": "ICU",
    "ER-1": "ER", "ER-2": "ER", "ER-3": "ER", "ER-4": "ER",
    "Ward-1": "Ward", "Ward-2": "Ward",
}

DOCTORS = {
    "Dr. Ahmed": "Cardiology",
    "Dr. Sara": "Trauma",
    "Dr. Bilal": "Neurology",
    "Dr. Hina": "General",
    "Dr. Omar": "General",
    "Dr. Zoya": "Trauma",
}


def random_patients(n=8, seed=3):
    """Random stress-test patients: (id, severity 1-5, needs_icu, specialty)."""
    import random
    rng = random.Random(seed)
    specs = ["Cardiology", "Trauma", "Neurology", "General"]
    out = []
    for i in range(1, n + 1):
        sev = rng.randint(1, 5)
        out.append((f"P{i}", sev, sev == 5 and rng.random() < 0.6,
                    "General" if sev <= 2 else rng.choice(specs[:3])))
    return out


def make_patients():
    """Sample patients: (id, severity 1-5, needs_icu, specialty)."""
    return [
        ("P1", 5, True, "Cardiology"),
        ("P2", 5, True, "Trauma"),
        ("P3", 4, False, "Neurology"),
        ("P4", 3, False, "Trauma"),
        ("P5", 2, False, "General"),
        ("P6", 1, False, "General"),
    ]


def build_domains(patients, beds=None, doctors=None):
    """beds / doctors default to the whole ward; pass only the free ones for live use."""
    beds = BEDS if beds is None else beds
    doctors = DOCTORS if doctors is None else doctors
    domains = {}
    for pid, sev, icu, spec in patients:
        dom = []
        for bed, bkind in beds.items():
            if icu and bkind != "ICU":
                continue
            if not icu and bkind == "ICU":
                continue  # keep ICU beds free for patients who need them
            if sev <= 2 and bkind == "ER":
                continue  # low severity goes to a ward bed
            for doc, dspec in doctors.items():
                if dspec == spec or (dspec == "General" and sev <= 2):
                    dom.append((bed, doc))
        domains[pid] = dom
    return domains


def _consistent(assignment, var, value):
    bed, doc = value
    return all(bed != b and doc != d for b, d in assignment.values())


def solve(patients, use_mrv=True, use_fc=True, beds=None, doctors=None, domains=None, max_nodes=None):
    """`domains` can be given ready-made. With `max_nodes` the search gives up (unsolved) after that many."""
    t0 = time.perf_counter()
    domains = build_domains(patients, beds, doctors) if domains is None else domains
    stats = {"backtracks": 0, "nodes": 0}
    variables = [p[0] for p in patients]

    def backtrack(assignment, doms):
        if len(assignment) == len(variables):
            return assignment
        unassigned = [v for v in variables if v not in assignment]
        var = min(unassigned, key=lambda v: len(doms[v])) if use_mrv else unassigned[0]
        for value in list(doms[var]):
            if max_nodes and stats["nodes"] >= max_nodes:
                return None
            stats["nodes"] += 1
            if not _consistent(assignment, var, value):
                continue
            assignment[var] = value
            new_doms = doms
            ok = True
            if use_fc:
                bed, doc = value
                new_doms = {}
                for v in variables:
                    if v in assignment:
                        new_doms[v] = doms[v]
                        continue
                    new_doms[v] = [x for x in doms[v] if x[0] != bed and x[1] != doc]
                    if not new_doms[v]:
                        ok = False
                        break
            if ok:
                res = backtrack(assignment, new_doms)
                if res is not None:
                    return res
            del assignment[var]
            stats["backtracks"] += 1
        return None

    sol = backtrack({}, domains)
    ms = (time.perf_counter() - t0) * 1000
    name = ("MRV" if use_mrv else "Static order") + (" + Forward Checking" if use_fc else "")
    return CSPResult(sol is not None, sol or {}, stats["backtracks"], stats["nodes"], ms, name)


def compare(patients):
    return [
        solve(patients, use_mrv=False, use_fc=False),
        solve(patients, use_mrv=True, use_fc=False),
        solve(patients, use_mrv=True, use_fc=True),
    ]
