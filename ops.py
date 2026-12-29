"""Operations layer: the live state of the dispatch centre and the rules that run it.

No Streamlit code here, so it can be tested from the console. The screens in views.py only call
these functions and draw the result.

Life of one emergency
    1. CALL        create_call         The call is recorded and rated (triage.py). Awaiting dispatch.
    2. DISPATCH    dispatch_ambulance  The fastest free ambulance is planned (A* route) and sent.
                                       En route to scene.
    3. ON SCENE    send_to_hospital    The paramedics' vitals are entered and the patient is re-rated. The
                                       best hospital with a free bed and a matching doctor is chosen and
                                       reserved. If no hospital has one, the patient goes to the nearest
                                       hospital and waits for a bed. Transporting.
    4. HOSPITAL    arrive, move_stage  Arrival is confirmed. Staff confirm every step through the ER
                   retriage, transfer  (triage, waiting, consultation, treatment, billing) until the patient
                   discharge           is discharged or admitted. Vitals are taken again while they wait.

Every action needs the signed-in admin and checks the current status under the lock. It raises ValueError
with a message for the user if the case has already been moved on, for example in another window.

State is kept in a file (data/state.json) so nothing is lost when the page is refreshed or the app
is restarted. Time is the real clock plus whatever has been skipped with the speed-up button.
"""
import copy
import functools
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import city
import csp
import fuzzy
import hmm
import markov
import ml
import rules
import search
import triage

STATE_FILE = Path(__file__).resolve().parent / "data" / "state.json"
STATE_VERSION = 3
LOCK = threading.RLock()

# --------------------------------------------------------------------------- resources
HOSPITALS = {
    "Central Hospital": {
        "beds": dict(csp.BEDS),
        "doctors": dict(csp.DOCTORS),
    },
    "North Clinic": {
        "beds": {"ER-1": "ER", "ER-2": "ER", "Ward-1": "Ward", "Ward-2": "Ward"},
        "doctors": {"Dr. Nadia": "General", "Dr. Kamran": "Cardiology", "Dr. Faiza": "Trauma"},
    },
    "East Medical": {
        "beds": {"ICU-1": "ICU", "ER-1": "ER", "ER-2": "ER", "Ward-1": "Ward", "Ward-2": "Ward"},
        "doctors": {"Dr. Imran": "Neurology", "Dr. Mehwish": "Trauma",
                    "Dr. Rizwan": "General", "Dr. Sana": "Cardiology"},
    },
}

FLEET = {"A-1": "Station A", "A-2": "Station A",
         "B-1": "Station B", "B-2": "Station B",
         "C-1": "Station C", "C-2": "Station C"}

# Patients already in the hospitals when the system starts for the first time:
# (hospital, bed, doctor, urgency 0-2, ER stage, description)
SEED_PATIENTS = [
    ("Central Hospital", "ICU-1", "Dr. Ahmed", 2, "Treatment", "Cardiac patient"),
    ("Central Hospital", "ER-1", "Dr. Sara", 1, "Consultation", "Fall injury"),
    ("Central Hospital", "Ward-1", "Dr. Hina", 0, "Billing", "Minor infection"),
    ("North Clinic", "ER-1", "Dr. Kamran", 1, "Waiting", "Chest discomfort"),
    ("East Medical", "Ward-1", "Dr. Rizwan", 0, "Waiting", "Fever"),
]

URGENCY = ml.URGENCY_NAMES              # ["Low", "Medium", "High"]
AWAITING = "Awaiting dispatch"
ACTIVE_STATUSES = ("En route to scene", "Transporting")         # an ambulance is assigned
OPEN_STATUSES = (AWAITING,) + ACTIVE_STATUSES + ("Waiting for bed",)
IN_HOSPITAL = ("Waiting for bed", "In ER", "Admitted")

# Longest acceptable minutes for Low, Medium and High urgency. Set by hand, not clinically validated.
DISPATCH_LIMIT = (30, 15, 5)
BED_LIMIT = (120, 60, 15)
RECHECK_AFTER = (60, 30, 15)            # vitals should be taken again after this long


class NotAllowed(ValueError):
    """Nobody is signed in, or not as the admin."""


# --------------------------------------------------------------------------- time
def now_min(state):
    """Current time in minutes: the real clock plus any time skipped with the speed-up button."""
    return time.time() / 60.0 + state.get("offset", 0.0)


def _zone():
    """The time zone from the setting MEDICORE_TIMEZONE, e.g. Asia/Karachi. None means this computer's own."""
    name = os.environ.get("MEDICORE_TIMEZONE", "").strip()
    try:
        return ZoneInfo(name) if name else None
    except (KeyError, ValueError, OSError):         # unknown name
        return None


def fmt_clock(t):
    return datetime.fromtimestamp(t * 60, _zone()).strftime("%H:%M")


def local_hour(state):
    return datetime.fromtimestamp(now_min(state) * 60, _zone()).hour


def traffic_for_hour(hour):
    """Typical traffic level (0 free .. 1 jammed) at this hour of the day."""
    if hour in (7, 8, 9, 16, 17, 18):
        return 0.75
    if hour >= 22 or hour < 6:
        return 0.2
    return 0.5


# --------------------------------------------------------------------------- state + saving
def new_state():
    t = time.time() / 60.0
    state = {
        "version": STATE_VERSION, "offset": 0.0,
        "ambulances": {u: {"station": s, "status": "Available", "incident": None} for u, s in FLEET.items()},
        "hospitals": {h: {"beds": {b: None for b in cfg["beds"]},
                          "doctors": {d: None for d in cfg["doctors"]}} for h, cfg in HOSPITALS.items()},
        "patients": {}, "incidents": [], "next_incident": 101, "log": [],
    }
    for n, (hosp, bed, doc, urg, flow, label) in enumerate(SEED_PATIENTS, start=1):
        pid = f"IN-{n}"
        state["patients"][pid] = {
            "pid": pid, "name": label, "hospital": hosp, "bed": bed, "doctor": doc, "urgency": urg,
            "status": "In ER", "flow": flow, "incident": None, "since": t - 20 * n, "case": None,
        }
        state["hospitals"][hosp]["beds"][bed] = pid
        state["hospitals"][hosp]["doctors"][doc] = pid
    _log(state, "System started: 6 ambulances ready, 3 hospitals open.")
    return state


def _json_default(o):
    if hasattr(o, "item"):          # numpy numbers
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Cannot save {type(o).__name__}")


def save(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=_json_default), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def load_state():
    """Read the saved state, or start fresh if there is none (or the file is damaged)."""
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if state.get("version") == STATE_VERSION:
                return state
        except (OSError, ValueError):
            pass
        try:
            os.replace(STATE_FILE, STATE_FILE.with_name("state.old.json"))
        except OSError:
            pass
    state = new_state()
    save(state)
    return state


def _log(state, text, user=None):
    who = f" (by {user['name']})" if user else ""
    state["log"].append([fmt_clock(now_min(state)), text + who])
    del state["log"][:-200]


def _step(state, inc, text, user=None, status=None):
    """Add a line to the incident's timeline and, if given, move it to a new status."""
    t = now_min(state)
    inc["timeline"].append({"t": t, "time": fmt_clock(t), "step": text,
                            "by": user["name"] if user else "System"})
    if status:
        inc.update(status=status, status_since=t)


# --------------------------------------------------------------------------- permissions
def is_admin(user):
    return bool(user) and user.get("role") == "admin"


def require_admin(user):
    if not is_admin(user):
        raise NotAllowed("Sign in as the admin to do this.")


def _require_status(inc, *statuses):
    if inc["status"] not in statuses:
        raise ValueError(f"Emergency #{inc['id']} has already been moved on. "
                         f"Its status is now: {inc['status']}.")


def _action(fn):
    """An action for the admin: check who is asking, then act under the lock and save."""
    @functools.wraps(fn)
    def wrapper(state, user, *args, **kwargs):
        require_admin(user)
        with LOCK:
            result = fn(state, user, *args, **kwargs)
            save(state)
            return result
    return wrapper


def reset_all():
    """Start again from an empty shift (used by developers; there is no button for it)."""
    with LOCK:
        STATE_FILE.unlink(missing_ok=True)


# --------------------------------------------------------------------------- queries
def snapshot(state, user):
    """A private copy of the state to draw a screen from.

    The live state is shared by every open window, so screens never read it directly.
    """
    require_admin(user)
    with LOCK:
        return copy.deepcopy(state)


def wait_priority(urgency, minutes, limits):
    """Fuzzy queue priority 0-100 from the urgency and the time waited compared with its limit."""
    return fuzzy.priority(URGENCY[urgency], minutes / limits[urgency])


def _queue_key(state, urgency, since, limits):
    """High urgency always comes first. Among the others a long wait can overtake a slightly higher urgency."""
    return (urgency < 2, -round(wait_priority(urgency, minutes_since(state, since), limits)), since)


def queue(state, *statuses):
    """Incidents in these statuses in the order they should be handled."""
    rows = [i for i in state["incidents"] if i["status"] in statuses]
    return sorted(rows, key=lambda i: _queue_key(
        state, i["urgency"], i["status_since"], DISPATCH_LIMIT if i["status"] == AWAITING else BED_LIMIT))


def patient_queue(state, hospital, *statuses):
    """One hospital's patients in these statuses in the order they should be handled."""
    rows = [p for p in state["patients"].values() if p["hospital"] == hospital and p["status"] in statuses]
    return sorted(rows, key=lambda p: _queue_key(state, p["urgency"], p["since"], BED_LIMIT))


def trend(p):
    """The patient's likely condition now, from all readings (hidden Markov model). None without two readings."""
    ratings = [r["urgency"] for r in p.get("readings", ())]
    return hmm.viterbi(ratings)[-1] if len(ratings) > 1 else None


def recheck_due(state, p):
    """True if the vitals of a patient in the ER are too old."""
    readings = p.get("readings")
    return bool(readings) and p["status"] in ("Waiting for bed", "In ER") \
        and minutes_since(state, readings[-1]["t"]) >= RECHECK_AFTER[p["urgency"]]


def alerts(state):
    """What needs attention now: (urgency, text), most urgent first."""
    out = []
    for i in queue(state, AWAITING):
        waited = minutes_since(state, i["status_since"])
        if waited >= DISPATCH_LIMIT[i["urgency"]]:
            out.append((i["urgency"], f"#{i['id']} has waited {waited} min for an ambulance "
                                      f"(limit {DISPATCH_LIMIT[i['urgency']]} min)."))
    for p in state["patients"].values():
        u = p["urgency"]
        if p["status"] == "Waiting for bed":
            inc = get_incident(state, p["incident"])
            waited = minutes_since(state, inc["status_since"])
            if waited >= BED_LIMIT[u]:
                out.append((u, f"{p['name']} has waited {waited} min for a bed at {p['hospital']} "
                               f"(limit {BED_LIMIT[u]} min)."))
        if p["status"] in ("Waiting for bed", "In ER"):
            if needs_other_bed(p):
                out.append((u, f"{p['name']} at {p['hospital']} now needs an ICU bed and is not in one."))
            if trend(p) in ("Unstable", "Critical") and p["readings"][-1]["urgency"] > p["readings"][0]["urgency"]:
                out.append((u, f"{p['name']} at {p['hospital']} is getting worse."))
        if recheck_due(state, p):
            out.append((u, f"{p['name']} at {p['hospital']}: vitals are {minutes_since(state, p['readings'][-1]['t'])} "
                           f"min old, take them again."))
    return sorted(out, key=lambda a: -a[0])


def minutes_since(state, t):
    return max(0, int(now_min(state) - t))


def free_resources(state, hospital):
    """Beds and doctors of one hospital that nobody holds right now."""
    occ = state["hospitals"][hospital]
    cfg = HOSPITALS[hospital]
    beds = {b: cfg["beds"][b] for b, p in occ["beds"].items() if p is None}
    docs = {d: cfg["doctors"][d] for d, p in occ["doctors"].items() if p is None}
    return beds, docs


def summary(state):
    beds_total = beds_free = icu_total = icu_free = 0
    for h, cfg in HOSPITALS.items():
        for b, kind in cfg["beds"].items():
            free = state["hospitals"][h]["beds"][b] is None
            beds_total += 1
            beds_free += free
            if kind == "ICU":
                icu_total += 1
                icu_free += free
    amb = state["ambulances"].values()
    pts = state["patients"].values()
    return {
        "awaiting": sum(1 for i in state["incidents"] if i["status"] == AWAITING),
        "active": sum(1 for i in state["incidents"] if i["status"] in ACTIVE_STATUSES),
        "amb_free": sum(1 for a in amb if a["status"] == "Available"), "amb_total": len(FLEET),
        "beds_free": beds_free, "beds_total": beds_total,
        "icu_free": icu_free, "icu_total": icu_total,
        "in_hospital": sum(1 for p in pts if p["status"] in ("In ER", "Admitted")),
        "waiting_bed": sum(1 for p in pts if p["status"] == "Waiting for bed"),
    }


def hospital_free_counts(state, hospital):
    beds, _ = free_resources(state, hospital)
    icu = sum(1 for k in beds.values() if k == "ICU")
    return len(beds), len(HOSPITALS[hospital]["beds"]), icu


def station_free_counts(state, station):
    units = [a for a in state["ambulances"].values() if a["station"] == station]
    return sum(1 for a in units if a["status"] == "Available"), len(units)


def get_incident(state, iid):
    for i in state["incidents"]:
        if i["id"] == iid:
            return i
    raise ValueError(f"Emergency #{iid} was not found.")


# --------------------------------------------------------------------------- the patient (for bed matching)
class Case:
    """The patient as the bed solver needs them, built from the paramedics' vitals and the urgency."""

    def __init__(self, vitals, urgency):
        f = vitals
        self.features, self.urgency = dict(f), int(urgency)
        facts = rules.vitals_facts(f)
        self.critical_signs = f.get("alertness") == "Responds to pain" or any(
            k in facts for k in ("unconscious", "oxygen_very_low", "pressure_very_low", "breathing_rate_danger"))
        if self.urgency == 2:
            self.severity, self.needs_icu = (5, True) if self.critical_signs else (4, False)
        elif self.urgency == 1:
            self.severity, self.needs_icu = 3, False
        else:
            self.severity, self.needs_icu = 2, False
        signs = f.get("signs", ())
        if f["bleeding"] or "major_injury" in signs:
            self.specialty = "Trauma"
        elif f["chest_pain"]:
            self.specialty = "Cardiology"
        elif not f["conscious"] or "stroke_signs" in signs or "seizure" in signs:
            self.specialty = "Neurology"
        else:
            self.specialty = "General"

    @property
    def urgency_name(self):
        return URGENCY[self.urgency]

    def csp_tuple(self, pid="new"):
        return (pid, self.severity, self.needs_icu, self.specialty)

    def bed_word(self):
        return "ICU bed" if self.needs_icu else ("ward bed" if self.severity <= 2 else "ER bed")

    def needs_text(self):
        return f"{self.bed_word()} + {self.specialty} doctor"


# --------------------------------------------------------------------------- routes, ambulances, hospitals
def run_search(graph, start, goal):
    """Fastest route between two places (A*)."""
    return search.astar(graph, start, goal)


def predict_response(reg_model, station, scene, traffic, urgency, hour):
    """Predicted minutes until the ambulance arrives (learned from past incidents)."""
    row = pd.DataFrame([{"dist_station_km": city.euclid_km(station, scene), "traffic": traffic,
                         "urgency": urgency, "hour": hour}])[ml.REG_FEATURES]
    return float(reg_model.predict(row)[0])


def roads_now(state, graph):
    """The road times in the traffic expected at this hour."""
    return city.with_traffic(graph, traffic_for_hour(local_hour(state)))


def ambulance_options(state, graph, scene):
    """One row per station that still has a free ambulance, fastest first."""
    graph = roads_now(state, graph)
    rows = []
    for station in city.nodes_of_kind("station"):
        units = [u for u, a in state["ambulances"].items()
                 if a["station"] == station and a["status"] == "Available"]
        if not units:
            continue
        res = run_search(graph, station, scene)
        rows.append({"unit": units[0], "station": station, "free_units": len(units), "result": res,
                     "minutes": res.cost if res.found else float("inf")})
    return sorted(rows, key=lambda r: r["minutes"])


def plan_ambulance(state, graph, reg_model, scene, urgency):
    """Pick the fastest free ambulance for a call. Returns None if none can reach the scene."""
    opts = [o for o in ambulance_options(state, graph, scene) if o["result"].found]
    if not opts:
        return None
    hour = local_hour(state)
    traffic = traffic_for_hour(hour)
    best = opts[0]
    best["predicted"] = predict_response(reg_model, best["station"], scene, traffic, urgency, hour)
    best["traffic"] = traffic
    return best


def find_slot(state, hospital, case):
    """A free bed with a matching free doctor at this hospital, or None."""
    beds, docs = free_resources(state, hospital)
    res = csp.solve([case.csp_tuple()], beds=beds, doctors=docs)
    return res.assignment["new"] if res.solved else None


def can_ever_treat(hospital, case):
    """True if this hospital has the right kind of bed and doctor at all, free or not."""
    cfg = HOSPITALS[hospital]
    return bool(csp.build_domains([case.csp_tuple("x")], cfg["beds"], cfg["doctors"])["x"])


def why_no_slot(state, hospital, case):
    if not can_ever_treat(hospital, case):
        return f"does not have {case.needs_text()}"
    beds, docs = free_resources(state, hospital)
    p = [case.csp_tuple("x")]
    if not csp.build_domains(p, beds, HOSPITALS[hospital]["doctors"])["x"]:
        return f"no free {case.bed_word()}"
    if not csp.build_domains(p, HOSPITALS[hospital]["beds"], docs)["x"]:
        return f"no free {case.specialty} doctor"
    return "bed and doctor do not fit together"


def hospital_options(state, graph, scene, case):
    """Every hospital with its route time and, if possible, a bed + doctor. Ready ones first, then fastest."""
    rows, graph = [], roads_now(state, graph)
    for h in HOSPITALS:
        res = run_search(graph, scene, h)
        slot = find_slot(state, h, case)
        rows.append({"hospital": h, "result": res,
                     "minutes": res.cost if res.found else float("inf"),
                     "slot": slot, "able": can_ever_treat(h, case), "reason": None if slot else why_no_slot(state, h, case)})
    return sorted(rows, key=lambda r: (r["slot"] is None, r["minutes"]))


def plan_hospital(state, graph, scene, case):
    """Best hospital with a free bed and doctor. If none, the nearest that can treat the patient (who waits)."""
    opts = hospital_options(state, graph, scene, case)
    reachable = [o for o in opts if o["result"].found]
    ready = [o for o in reachable if o["slot"]]
    if ready:
        return {"option": ready[0], "waiting": False, "options": opts}
    able = [o for o in reachable if o["able"]]
    return {"option": min(able or reachable, key=lambda o: o["minutes"]), "waiting": True, "options": opts}


# --------------------------------------------------------------------------- actions
@_action
def create_call(state, user, *, call, call_text, scene, urgency, reasons):
    """Step 1: record the call. It joins the dispatch queue without an ambulance."""
    if scene not in city.NODES:
        raise ValueError("Choose where the emergency is.")
    t = now_min(state)
    iid = state["next_incident"]
    state["next_incident"] += 1
    inc = {
        "id": iid, "time": fmt_clock(t), "t": t, "scene": scene,
        "call": dict(call), "call_text": call_text, "urgency1": int(urgency), "urgency": int(urgency),
        "reasons1": list(reasons), "reasons": list(reasons),
        "unit": None, "station": None, "scene_route": [], "scene_min": None,
        "predicted_min": None, "traffic": None,
        "status": AWAITING, "status_since": t, "timeline": [],
        "vitals": None, "patient": None, "hospital": None,
        "hospital_route": [], "hospital_min": None, "bed": None, "doctor": None, "waiting_for_bed": False,
        "specialty": None, "needs_icu": False,
    }
    state["incidents"].append(inc)
    _step(state, inc, f"Call recorded, rated {URGENCY[inc['urgency']]}", user)
    _log(state, f"#{iid} {URGENCY[inc['urgency']]} urgency at {scene}: call recorded, awaiting dispatch.", user)
    return iid


@_action
def dispatch_ambulance(state, user, graph, reg_model, iid, unit):
    """Step 2: send the planned ambulance.

    `unit` is the ambulance that was shown on the screen. The plan is made again here, under the lock. If it
    no longer gives that ambulance, nothing is sent and the admin is asked to review the new plan.
    """
    inc = get_incident(state, iid)
    _require_status(inc, AWAITING)
    amb = plan_ambulance(state, graph, reg_model, inc["scene"], inc["urgency"])
    if amb is None:
        raise ValueError(f"No ambulance is free. Emergency #{iid} stays in the queue.")
    if amb["unit"] != unit:
        raise ValueError(f"The plan for emergency #{iid} has changed: {amb['unit']} from {amb['station']} is now "
                         f"the fastest free ambulance, not {unit}. Review it and dispatch again.")
    state["ambulances"][unit].update(status="En route", incident=iid)
    inc.update(unit=unit, station=amb["station"], scene_route=list(amb["result"].path),
               scene_min=amb["result"].cost, predicted_min=round(float(amb["predicted"]), 1),
               traffic=amb["traffic"])
    _step(state, inc, f"{unit} dispatched from {amb['station']}", user, "En route to scene")
    _log(state, f"#{iid} at {inc['scene']}: {unit} sent from {amb['station']}.", user)
    return inc


def _reading(state, user, vitals, urgency):
    t = now_min(state)
    return {"t": t, "time": fmt_clock(t), "urgency": int(urgency), "vitals": dict(vitals), "by": user["name"]}


def _reserve(state, hospital, bed, doctor, pid):
    state["hospitals"][hospital]["beds"][bed] = pid
    state["hospitals"][hospital]["doctors"][doctor] = pid


def needs_other_bed(p):
    """True for a patient in the ER whose condition now calls for an ICU bed."""
    c = p["case"]
    return bool(c and p["bed"] and p["status"] == "In ER" and Case(c["vitals"], c["urgency"]).needs_icu
                and HOSPITALS[p["hospital"]]["beds"][p["bed"]] != "ICU")


@_action
def send_to_hospital(state, user, graph, iid, vitals, urgency, reasons, hospital, waiting):
    """Step 3: re-rate with the paramedics' vitals, choose the hospital, reserve bed + doctor.

    `hospital` and `waiting` are what was shown on the screen. If the best choice has changed since then,
    nothing is reserved and the admin is asked to review the new one.
    """
    inc = get_incident(state, iid)
    _require_status(inc, "En route to scene")
    case = Case(vitals, urgency)
    plan = plan_hospital(state, graph, inc["scene"], case)      # re-checked now, under the lock
    opt = plan["option"]
    if (opt["hospital"], plan["waiting"]) != (hospital, waiting):
        raise ValueError(f"Beds have changed since you opened this case. The best choice is now {opt['hospital']}"
                         + (", where the patient would wait for a bed" if plan["waiting"] else "")
                         + ". Review it and send again.")
    slot = opt["slot"]
    pid = f"PT-{iid}"
    state["patients"][pid] = {
        "pid": pid, "name": f"Emergency #{iid}", "hospital": hospital,
        "bed": slot[0] if slot else None, "doctor": slot[1] if slot else None,
        "urgency": case.urgency, "status": "Transporting", "flow": "Triage", "incident": iid,
        "since": now_min(state), "case": {"vitals": dict(vitals), "urgency": case.urgency},
        "readings": [_reading(state, user, vitals, case.urgency)],
    }
    if slot:
        _reserve(state, hospital, slot[0], slot[1], pid)
    inc.update(
        vitals=dict(vitals), urgency=case.urgency, reasons=list(reasons), patient=pid, hospital=hospital,
        hospital_route=list(opt["result"].path), hospital_min=opt["result"].cost,
        bed=slot[0] if slot else None, doctor=slot[1] if slot else None, waiting_for_bed=slot is None,
        specialty=case.specialty, needs_icu=case.needs_icu)
    _step(state, inc, f"Vitals entered, rated {case.urgency_name}, sent to {hospital}"
          + (f" ({slot[0]}, {slot[1]} reserved)" if slot else " (no bed yet)"), user, "Transporting")
    if slot:
        _log(state, f"#{iid} rated {case.urgency_name} on scene: going to {hospital}, "
                    f"{slot[0]} with {slot[1]} reserved.", user)
    else:
        _log(state, f"#{iid} rated {case.urgency_name} on scene: no hospital has a free {case.needs_text()}. "
                    f"Going to {hospital}, the nearest that can treat it, to wait for a bed.", user)
    return inc


def _try_assign(state, p):
    """Give a patient without a bed the first suitable one that has become free."""
    c = p["case"]
    if not c:
        return False
    slot = find_slot(state, p["hospital"], Case(c["vitals"], c["urgency"]))
    if not slot:
        return False
    p["bed"], p["doctor"] = slot
    _reserve(state, p["hospital"], slot[0], slot[1], p["pid"])
    return True


def _assign_waiting(state):
    """After a bed or doctor frees up, give it to the patient who should have it first."""
    for p in state["patients"].values():
        if needs_other_bed(p):
            _to_icu(state, p)
        elif p["status"] == "Admitted":
            _to_ward(state, p)
    waiting = [p for p in state["patients"].values()
               if p["bed"] is None and p["status"] in ("Transporting", "Waiting for bed")]
    for p in sorted(waiting, key=lambda p: _queue_key(state, p["urgency"], p["since"], BED_LIMIT)):
        if not _try_assign(state, p):
            continue
        inc = get_incident(state, p["incident"])
        inc.update(bed=p["bed"], doctor=p["doctor"], waiting_for_bed=False)
        if p["status"] == "Waiting for bed":
            p.update(status="In ER", flow="Triage")
            _step(state, inc, f"{p['bed']} with {p['doctor']} assigned", status="In ER")
            _log(state, f"{p['name']} got {p['bed']} with {p['doctor']} at {p['hospital']}.")
        else:
            _step(state, inc, f"{p['bed']} with {p['doctor']} reserved")
            _log(state, f"{p['name']}: {p['bed']} with {p['doctor']} reserved at {p['hospital']}.")


@_action
def arrive(state, user, iid):
    """Step 4: the ambulance arrived. It becomes free and the patient enters the ER."""
    inc = get_incident(state, iid)
    _require_status(inc, "Transporting")
    inc["transfer"] = False
    state["ambulances"][inc["unit"]].update(status="Available", incident=None)
    p = state["patients"][inc["patient"]]
    if p["bed"] is None:
        _try_assign(state, p)
    if p["bed"] is None:
        p["status"] = "Waiting for bed"
        _step(state, inc, f"Arrived at {p['hospital']}, waiting for a bed", user, "Waiting for bed")
        _log(state, f"#{iid} arrived at {p['hospital']} and is waiting for a bed. {inc['unit']} is free again.", user)
    else:
        p.update(status="In ER", flow="Triage")
        inc.update(bed=p["bed"], doctor=p["doctor"], waiting_for_bed=False)
        _step(state, inc, f"Arrived at {p['hospital']}, {p['bed']} with {p['doctor']}", user, "In ER")
        _log(state, f"#{iid} arrived at {p['hospital']}. {inc['unit']} is free again.", user)


def _release(state, p):
    if p["bed"]:
        occ = state["hospitals"][p["hospital"]]
        occ["beds"][p["bed"]] = None
        if p["doctor"]:
            occ["doctors"][p["doctor"]] = None


@_action
def cancel(state, user, iid):
    """Cancel an emergency at any point until the patient arrives at the hospital."""
    inc = get_incident(state, iid)
    _require_status(inc, AWAITING, *ACTIVE_STATUSES)
    if inc.get("transfer"):
        raise ValueError(f"Emergency #{iid} is moving between hospitals and cannot be cancelled.")
    if inc["unit"]:
        state["ambulances"][inc["unit"]].update(status="Available", incident=None)
    if inc["patient"]:
        p = state["patients"][inc["patient"]]
        _release(state, p)
        p["status"] = "Cancelled"
    released = [x for x in (inc["unit"], inc["bed"], inc["doctor"]) if x]
    _step(state, inc, "Cancelled", user, "Cancelled")
    _log(state, f"#{iid} cancelled." + (f" Released: {', '.join(released)}." if released else ""), user)
    _assign_waiting(state)


def _discharge(state, p, user=None):
    _release(state, p)
    p["status"] = "Discharged"
    if p["incident"]:
        _step(state, get_incident(state, p["incident"]), f"Discharged from {p['hospital']}", user, "Discharged")
    freed = f": {' and '.join(x for x in (p['bed'], p['doctor']) if x)} free" if p["bed"] else " without needing a bed"
    _log(state, f"{p['name']} left {p['hospital']}{freed}.", user)


@_action
def discharge(state, user, pid):
    """The patient leaves the hospital. This also works for a patient who is still waiting for a bed."""
    p = state["patients"].get(pid)
    if p is None:
        raise ValueError("This patient was not found.")
    if p["status"] not in IN_HOSPITAL:
        raise ValueError(f"{p['name']} cannot be discharged. The status is now: {p['status']}.")
    _discharge(state, p, user)
    _assign_waiting(state)


@_action
def speed_up(state, user, minutes=15):
    """Skip ahead in time (for testing and training). Nothing moves by itself, but waiting times grow."""
    state["offset"] += minutes
    _log(state, f"Time skipped ahead by {minutes} minutes.", user)


def _to_icu(state, p):
    """Move a patient who got worse to an ICU bed in the same building, if one and a doctor are free."""
    old = (p["bed"], p["doctor"])
    _release(state, p)
    slot = find_slot(state, p["hospital"], Case(p["case"]["vitals"], p["case"]["urgency"]))
    if slot is None:
        _reserve(state, p["hospital"], *old, p["pid"])
        return
    p["bed"], p["doctor"] = slot
    _reserve(state, p["hospital"], *slot, p["pid"])
    _moved(state, p, f"Moved from {old[0]} to {slot[0]} with {slot[1]}")


def _to_ward(state, p):
    """An admitted patient leaves the ER bed and doctor as soon as a ward bed is free. ICU patients stay."""
    kinds = HOSPITALS[p["hospital"]]["beds"]
    kind, occ = kinds[p["bed"]], state["hospitals"][p["hospital"]]
    free = [b for b, who in occ["beds"].items() if who is None and kinds[b] == "Ward"]
    if kind == "ICU" or p["doctor"] is None or (kind == "ER" and not free):
        return
    old = p["bed"]
    _release(state, p)
    p["bed"], p["doctor"] = (free[0] if kind == "ER" else old), None
    occ["beds"][p["bed"]] = p["pid"]
    _moved(state, p, f"In {p['bed']}, looked after by the ward team")


def _moved(state, p, text):
    if p["incident"]:
        inc = get_incident(state, p["incident"])
        inc.update(bed=p["bed"], doctor=p["doctor"])
        _step(state, inc, text)
    _log(state, f"{p['name']} at {p['hospital']}: {text[0].lower() + text[1:]}.")


def _patient(state, pid, *statuses):
    p = state["patients"].get(pid)
    if p is None:
        raise ValueError("This patient was not found.")
    if p["status"] not in statuses:
        raise ValueError(f"{p['name']} has already been moved on. The status is now: {p['status']}.")
    return p


def next_steps(flow):
    """Possible next ER stages with their usual share, most likely first (Markov chain)."""
    row = markov.P[markov.IDX[flow]]
    steps = [(s, float(row[k])) for s, k in markov.IDX.items() if row[k] > 0 and s != flow]
    return sorted(steps, key=lambda x: -x[1])


@_action
def move_stage(state, user, pid, seen, to):
    """Staff confirm the patient's next ER stage. `seen` is the stage that was shown on the screen."""
    p = _patient(state, pid, "In ER")
    if p["flow"] != seen:
        raise ValueError(f"{p['name']} has already been moved on. The stage is now: {p['flow']}.")
    if to not in dict(next_steps(seen)):
        raise ValueError(f"A patient cannot go from {seen} to {to}.")
    if to == "Discharged":
        _discharge(state, p, user)
    else:
        p["flow"] = to
        text, status = f"Stage: {to}", None
        if to == "Admitted":
            p["status"] = status = "Admitted"
            text = f"Admitted at {p['hospital']}"
        if p["incident"]:
            _step(state, get_incident(state, p["incident"]), text, user, status)
        _log(state, f"{p['name']} at {p['hospital']}: {text[0].lower() + text[1:]}.", user)
    _assign_waiting(state)


@_action
def retriage(state, user, pid, vitals):
    """New vitals for a patient in the hospital. The rating, the queue and the bed follow from them."""
    p = _patient(state, pid, *IN_HOSPITAL)
    urgency, reasons = triage.vitals_rules(vitals)
    before = p["urgency"]
    p.setdefault("readings", []).append(_reading(state, user, vitals, urgency))
    p.update(urgency=urgency, case={"vitals": dict(vitals), "urgency": urgency})
    text = f"Vitals taken again, rated {URGENCY[urgency]}" + (f" (was {URGENCY[before]})" if urgency != before else "")
    if p["incident"]:
        case, inc = Case(vitals, urgency), get_incident(state, p["incident"])
        inc.update(vitals=dict(vitals), urgency=urgency, reasons=list(reasons), specialty=case.specialty,
                   needs_icu=case.needs_icu)
        _step(state, inc, text, user)
    _log(state, f"{p['name']} at {p['hospital']}: {text[0].lower() + text[1:]}.", user)
    _assign_waiting(state)
    return urgency


def plan_transfer(state, graph, p):
    """Another hospital that is ready for a patient who is stuck here: (option, ambulance) or None."""
    if not p["incident"] or not (p["status"] == "Waiting for bed" or needs_other_bed(p)):
        return None
    case = Case(p["case"]["vitals"], p["case"]["urgency"])
    ready = [o for o in hospital_options(state, graph, p["hospital"], case)
             if o["slot"] and o["result"].found and o["hospital"] != p["hospital"]]
    units = [a for a in ambulance_options(state, graph, p["hospital"]) if a["result"].found]
    return (ready[0], units[0]) if ready and units else None


@_action
def transfer(state, user, graph, pid, hospital):
    """Take a patient who cannot get the right bed here to another hospital that has one."""
    p = _patient(state, pid, "Waiting for bed", "In ER")
    plan = plan_transfer(state, graph, p)
    if plan is None or plan[0]["hospital"] != hospital:
        raise ValueError(f"{hospital} can no longer take {p['name']}, or no ambulance is free. Review the case again.")
    opt, amb = plan
    start, inc = p["hospital"], get_incident(state, p["incident"])
    _release(state, p)
    bed, doctor = opt["slot"]
    p.update(hospital=hospital, bed=bed, doctor=doctor, status="Transporting")
    _reserve(state, hospital, bed, doctor, pid)
    state["ambulances"][amb["unit"]].update(status="En route", incident=inc["id"])
    inc.update(unit=amb["unit"], station=amb["station"], hospital=hospital, bed=bed, doctor=doctor,
               waiting_for_bed=False, transfer=True, hospital_route=list(opt["result"].path),
               hospital_min=opt["result"].cost)
    _step(state, inc, f"Transfer from {start} to {hospital} with {amb['unit']} ({bed}, {doctor} reserved)",
          user, "Transporting")
    _log(state, f"#{inc['id']} is moving from {start} to {hospital} with {amb['unit']}.", user)
    _assign_waiting(state)


# --------------------------------------------------------------------------- many patients at once
def plan_mass_casualty(state, graph, scene, patients):
    """Places for many patients from one scene, as a constraint problem over the free beds of all hospitals.

    `patients` are (id, severity 1-5, needs_icu, specialty). Patients are added one by one, sickest first, and
    everybody already placed may be moved to make room. Nothing is reserved. Returns (rows, left over, result).
    """
    roads = roads_now(state, graph)
    minutes = {h: run_search(roads, scene, h).cost for h in HOSPITALS}
    free = {h: free_resources(state, h) for h in sorted(HOSPITALS, key=minutes.get)}
    domains = {p[0]: [((h, bed), doc) for h, (beds, docs) in free.items()
                      for bed, doc in csp.build_domains([p], beds, docs)[p[0]]] for p in patients}
    placed, left, best = [], [], None
    for p in sorted(patients, key=lambda p: -p[1]):
        res = csp.solve(placed + [p], domains=domains, max_nodes=2000) if domains[p[0]] else None
        if res and res.solved:
            placed, best = placed + [p], res
        else:
            left.append(p)
    rows = [{"id": p[0], "hospital": best.assignment[p[0]][0][0], "bed": best.assignment[p[0]][0][1],
             "doctor": best.assignment[p[0]][1], "minutes": minutes[best.assignment[p[0]][0][0]]} for p in placed]
    return rows, left, best


# --------------------------------------------------------------------------- patient stay estimate
@functools.lru_cache(maxsize=1)
def _flow():
    return markov.absorbing_analysis()


def stay_estimate(flow_state="Triage"):
    """Expected minutes until the patient leaves the ER, and the chance of each way out."""
    a = _flow()
    if flow_state not in a["names"]:
        return None
    return {"minutes": a["expected_minutes"][flow_state],
            "p_discharged": a["absorb_probs"][flow_state]["Discharged"],
            "p_admitted": a["absorb_probs"][flow_state]["Admitted"]}
