"""The screens: sign-in, and one console from which the admin runs everything.

The parts marked @ui.live update on their own every few seconds. They draw from ui.view(), a private
copy of the shared state. Forms are kept outside them, so an update never touches a half-filled form.
"""
import secrets

import numpy as np
import pandas as pd
import streamlit as st

import adversarial as adv
import auth
import city
import ml
import ops
import rules
import triage
import triage_intake
import ui_common as ui

AREAS = city.nodes_of_kind("area")
BLEED = triage.BLEEDING_LEVELS            # ["None", "Minor", "Heavy"]
CALL_DEFAULTS = {"call_text": "", "c_age": None, "c_scene": None, "c_awake": "Yes",
                 "c_breath": "Yes", "c_chest": "No", "c_bleed": "None", "c_signs": [], "c_concern": ""}


# =============================================================== Sign in
def _sign_in(user):
    st.session_state.clear()
    st.session_state["user"] = user
    st.rerun()


def login_page():
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        try:
            first_start = not auth.admin_exists()
        except ValueError as e:
            st.error(str(e))
            return
        if first_start:
            if _on_this_computer():
                _create_admin()
            else:
                ui.page_header("Not set up yet", "The admin account can only be created on the computer that runs MediCore.")
                st.info("For an online server, add the account to its Secrets. The README explains how.")
            return
        ui.page_header("Sign in", "MediCore ambulance dispatch and ER triage")
        with st.form("login"):
            name = st.text_input("Username")
            password = st.text_input("Password", type="password")
            sent = st.form_submit_button("Sign in", type="primary", width="stretch")
        if sent:
            user = auth.authenticate(name, password)
            if user is None:
                st.error("Wrong username or password.")
            else:
                _sign_in(user)


def _on_this_computer():
    """True if the page was opened as localhost. Otherwise any visitor could claim the admin account."""
    host = (st.context.headers.get("Host") or "").lower()
    return host.rsplit(":", 1)[0] in ("localhost", "127.0.0.1", "[::1]")


def _create_admin():
    ui.page_header("Create the admin account", "First start: choose the username and password that will run MediCore.")
    with st.form("create_admin"):
        name = st.text_input("Username")
        password = st.text_input("Password", type="password", help=f"At least {auth.MIN_PASSWORD} characters.")
        again = st.text_input("Password again", type="password")
        sent = st.form_submit_button("Create account", type="primary", width="stretch")
    if sent:
        try:
            if password != again:
                raise ValueError("The two passwords are not the same.")
            user = auth.create_admin(name, password)
        except ValueError as e:
            st.error(str(e))
            return
        _sign_in(user)


# =============================================================== shared pieces
def _waited(S, inc):
    return f"{ops.minutes_since(S, inc['status_since'])} min in this status, call received {inc['time']}"


def _call_facts(call):
    return ", ".join([f"age {call['age']}", "awake" if call["conscious"] else "unconscious",
                      "breathing normally" if call["breathing_normal"] else "not breathing normally",
                      "chest pain" if call["chest_pain"] else "no chest pain",
                      f"bleeding: {BLEED[call['bleeding_level']].lower()}"]
                     + [rules.SIGNS[x].lower() for x in call.get("signs", ())])


def _bed_text(inc):
    return f"{inc['bed']} with {inc['doctor']} reserved" if inc["bed"] else "no bed yet, will wait on arrival"


def _cancel_button(inc):
    st.button("Cancel", key=f"cancel_{inc['id']}", on_click=ui.act, width="stretch",
              args=(ops.cancel, f"Emergency #{inc['id']} cancelled.", inc["id"]))


def _signs_input(key, **kw):
    st.multiselect("Other warning signs", list(rules.SIGNS), format_func=rules.SIGNS.get, key=key,
                   placeholder="None", **kw)


def _concern_input(key, **kw):
    st.text_input("Staff concern (optional, raises the rating one level)", key=key, max_chars=120,
                  placeholder="Reason, e.g. looks much worse than the numbers", **kw)


# =============================================================== New call
def _read_call():
    """Fill the form from what the caller said."""
    s = st.session_state
    f, _ = triage_intake.llm_parse(s.get("call_text", ""))
    if f["age"]:
        s["c_age"] = int(f["age"])
    s["c_awake"] = "Yes" if f["conscious"] else "No"
    s["c_breath"] = "Yes" if f["breathing_normal"] else "No"
    s["c_chest"] = "Yes" if f["chest_pain"] else "No"
    s["c_bleed"] = BLEED[int(f["bleeding_level"])]
    s["c_signs"] = list(f["signs"])


def _send_call(form_id, call, text, scene, urgency, reasons):
    s = st.session_state
    if s.get("form_id") != form_id:         # a second click on a call that was already sent
        return
    try:
        iid = ops.create_call(ui.state(), ui.user(), call=call, call_text=text, scene=scene,
                              urgency=urgency, reasons=reasons)
    except ValueError as e:
        ui.notify("error", str(e), "form")
        return
    ui.notify("ok", f"Emergency #{iid} sent to dispatch.", "form")
    s.update(CALL_DEFAULTS, form_id=secrets.token_hex(8))


def _call_form():
    s = st.session_state
    s.setdefault("form_id", secrets.token_hex(8))
    st.markdown("#### New call")
    ui.notice("form")
    with st.container(border=True):
        st.text_area("What the caller says (optional)", key="call_text", height=80, on_change=_read_call,
                     placeholder="e.g. 58 years old, unconscious after a road accident, bleeding heavily")
        st.button("Fill the form from the text", on_click=_read_call, width="stretch")
        a, b = st.columns(2)
        a.number_input("Patient age", 0, 110, value=None, step=1, placeholder="Years", key="c_age")
        b.selectbox("Where is the emergency?", AREAS, index=None, placeholder="Choose a place", key="c_scene")
        a.radio("Awake?", ["Yes", "No"], horizontal=True, key="c_awake")
        b.radio("Breathing normally?", ["Yes", "No"], horizontal=True, key="c_breath")
        a.radio("Chest pain?", ["No", "Yes"], horizontal=True, key="c_chest")
        b.radio("Bleeding", BLEED, horizontal=True, key="c_bleed")
        _signs_input("c_signs")
        _concern_input("c_concern")

        age, scene = s.get("c_age"), s.get("c_scene")
        if age is None or scene is None:
            st.info("Enter the patient's age and the location to rate the call.")
            return
        call = {"age": int(age), "conscious": int(s["c_awake"] == "Yes"),
                "breathing_normal": int(s["c_breath"] == "Yes"), "chest_pain": int(s["c_chest"] == "Yes"),
                "bleeding_level": BLEED.index(s["c_bleed"]),
                "signs": sorted(s["c_signs"]), "concern": s["c_concern"].strip()}
        r = triage.rate_call(ui.models()["call"], call)
        ui.rating_block(r, "Rated from the call")
        st.button("Send to dispatch", type="primary", width="stretch", on_click=_send_call,
                  args=(s["form_id"], call, s.get("call_text", ""), scene, r["urgency"], r["reasons"]))


# =============================================================== Live map
@ui.live
def _summary():
    S = ui.view()
    sm = ops.summary(S)
    k = st.columns(6)
    k[0].metric("Awaiting dispatch", sm["awaiting"])
    k[1].metric("Ambulances on a call", sm["active"])
    k[2].metric("Ambulances free", f"{sm['amb_free']} / {sm['amb_total']}")
    k[3].metric("Beds free", f"{sm['beds_free']} / {sm['beds_total']}")
    k[4].metric("ICU beds free", f"{sm['icu_free']} / {sm['icu_total']}")
    k[5].metric("Waiting for a bed", sm["waiting_bed"])


def _plan(S, inc):
    return ops.plan_ambulance(S, ui.graph(), ui.regression(), inc["scene"], inc["urgency"])


@ui.live
def _map():
    S = ui.view()
    st.markdown("#### Live map")
    waiting = ops.queue(S, ops.AWAITING)
    plan = _plan(S, waiting[0]) if waiting else None
    ui.live_map(S, [ui.planned_layer(plan["result"].path)] if plan else [])
    st.caption("The dotted line is the planned route for the first call awaiting dispatch.")


# =============================================================== Emergencies in progress
def _awaiting_card(S, inc):
    plan = _plan(S, inc)
    with ui.case_card(inc, _waited(S, inc), "Caller reports: " + _call_facts(inc["call"]),
                      "Why: " + "; ".join(inc["reasons"])):
        if plan is None:
            st.warning("No ambulance is free. The call stays in the queue.")
        else:
            st.markdown(f"Planned: **{plan['unit']}** from {plan['station']}, arrives in "
                        f"**{plan['minutes']:.0f} min** in the current traffic ({plan['traffic']:.0%})  \n"
                        f"Similar past calls took {plan['predicted']:.1f} min")
            st.button("Dispatch ambulance", key=f"send_{inc['id']}", type="primary", width="stretch",
                      on_click=ui.act, args=(ops.dispatch_ambulance, f"{plan['unit']} is on its way to {inc['scene']}.",
                                             ui.graph(), ui.regression(), inc["id"], plan["unit"]))
        _cancel_button(inc)
        ui.timeline_toggle(inc, "board")


def _en_route_card(S, inc):
    with ui.case_card(inc, f"{inc['unit']} from {inc['station']}, {inc['scene_min']:.0f} min, "
                           f"similar past calls took {inc['predicted_min']} min", _waited(S, inc),
                      "Caller reports: " + _call_facts(inc["call"])):
        is_open = st.session_state.get("open_case") == inc["id"]
        if st.button("Vitals form is open" if is_open else "Enter vitals", key=f"open_{inc['id']}", type="primary",
                     disabled=is_open, width="stretch"):
            st.session_state["open_case"] = inc["id"]
            st.rerun()
        _cancel_button(inc)
        ui.timeline_toggle(inc, "board")


def _transport_card(S, inc):
    lines = [f"{inc['unit']} to {inc['hospital']}, {inc['hospital_min']:.0f} min", _bed_text(inc)]
    if inc["urgency"] != inc["urgency1"]:
        lines.append(f"Urgency changed on scene from {ops.URGENCY[inc['urgency1']]} to {ops.URGENCY[inc['urgency']]}")
    with ui.case_card(inc, *lines, "Why: " + "; ".join(inc["reasons"]), _waited(S, inc)):
        st.button("Arrived at hospital", key=f"arrive_{inc['id']}", type="primary", width="stretch",
                  on_click=ui.act, args=(ops.arrive, f"Emergency #{inc['id']} has arrived.", inc["id"]))
        if not inc.get("transfer"):
            _cancel_button(inc)
        ui.timeline_toggle(inc, "board")


def _condition(S, p):
    """How the patient is doing: the last reading and the trend."""
    if not p.get("readings"):
        return []
    last, trend = p["readings"][-1], ops.trend(p)
    return [f"Vitals taken {ops.minutes_since(S, last['t'])} min ago" + (", due again" if ops.recheck_due(S, p) else "")
            + (f". Condition: {trend.lower()}" if trend else "")]


def _patient_buttons(S, p, place):
    """Confirm the next ER stage, take the vitals again, or move to another hospital."""
    message = "main" if place == "board" else place
    if p["status"] == "In ER":
        steps = [s for s, _ in ops.next_steps(p["flow"]) if s != "Discharged"]
        for s in steps:
            st.button("Admit to a ward" if s == "Admitted" else f"Move to {s}", key=f"{place}_{s}_{p['pid']}",
                      type="primary" if s == steps[0] and s != "Admitted" else "secondary", width="stretch",
                      on_click=ui.act, args=(ops.move_stage, f"{p['name']}: {s.lower()}.", p["pid"], p["flow"], s),
                      kwargs={"place": message})
    if st.button("Take vitals again", key=f"{place}_recheck_{p['pid']}", width="stretch"):
        st.session_state["open_patient"] = p["pid"]
        st.rerun()
    plan = ops.plan_transfer(S, ui.graph(), p)
    if plan:
        to = plan[0]["hospital"]
        st.button(f"Transfer to {to}", key=f"{place}_transfer_{p['pid']}", width="stretch", on_click=ui.act,
                  args=(ops.transfer, f"{p['name']} is moving to {to}.", ui.graph(), p["pid"], to),
                  kwargs={"place": message})


def _hospital_card(S, inc):
    p = S["patients"][inc["patient"]]
    if inc["status"] == "Waiting for bed":
        need = ops.Case(inc["vitals"], inc["urgency"]).needs_text()
        lines = [f"At {inc['hospital']}, needs a free {need}. It is assigned as soon as one is free."]
    else:
        lines = [f"{inc['hospital']}, {inc['bed']} with {inc['doctor'] or 'the ward team'}"]
        if inc["status"] == "In ER":
            lines.append(f"Stage: {p['flow']}, about {ops.stay_estimate(p['flow'])['minutes']:.0f} min left")
    with ui.case_card(inc, *lines, *_condition(S, p), _waited(S, inc)):
        _patient_buttons(S, p, "board")
        st.button("Discharge", key=f"leave_{inc['id']}", width="stretch", on_click=ui.act,
                  args=(ops.discharge, f"{p['name']} discharged.", p["pid"]))
        ui.timeline_toggle(inc, "board")


BOARD = [("Awaiting dispatch", (ops.AWAITING,), _awaiting_card, "No calls are waiting."),
         ("En route to scene", ("En route to scene",), _en_route_card, "No ambulance is on its way to a scene."),
         ("Transporting", ("Transporting",), _transport_card, "No patient is being transported."),
         ("In hospital", ops.IN_HOSPITAL, _hospital_card, "No emergency patients in hospital.")]


@ui.live
def _board():
    S = ui.view()
    st.markdown("#### Emergencies in progress")
    ui.notice()
    for col, (title, statuses, card, empty) in zip(st.columns(4), BOARD):
        with col:
            cases = ops.queue(S, *statuses)
            st.markdown(f"**{title}** ({len(cases)})")
            if not cases:
                st.caption(empty)
            for inc in cases:
                card(S, inc)


# =============================================================== Paramedics' report
def _vitals_form(iid, known):
    """`known` is what the call or the last reading already says. The measurements always start empty."""
    c1, c2, c3 = st.columns(3)
    c1.number_input("Heart rate (bpm)", 20, 250, value=None, step=1, key=f"v_hr_{iid}")
    c2.number_input("Systolic BP", 40, 260, value=None, step=1, key=f"v_bp_{iid}")
    c3.number_input("Breaths per minute", 0, 100, value=None, step=1, key=f"v_rr_{iid}")
    c1.number_input("Oxygen SpO2 (%)", 50, 100, value=None, step=1, key=f"v_sp_{iid}")
    c2.number_input("Temperature (\u00b0C)", 30.0, 44.0, value=None, step=0.1, format="%.1f", key=f"v_t_{iid}")
    c3.number_input("Age", 0, 110, value=known.get("age"), step=1, key=f"v_age_{iid}")
    d1, d2, d3, d4 = st.columns([1.5, 1, 1, 1], vertical_alignment="bottom")
    alert = known.get("alertness") or ("Alert" if known.get("conscious", 1) else "Unresponsive")
    d1.selectbox("Alertness", rules.ALERTNESS, index=rules.ALERTNESS.index(alert), key=f"v_al_{iid}")
    d2.number_input("Pain (0-10)", 0, 10, value=0, step=1, key=f"v_pn_{iid}")
    d3.checkbox("Chest pain", value=bool(known.get("chest_pain")), key=f"v_cp_{iid}")
    d4.checkbox("Bleeding", value=bool(known.get("bleeding_level") or known.get("bleeding")), key=f"v_bl_{iid}")
    _signs_input(f"v_sg_{iid}", default=list(known.get("signs", ())))
    _concern_input(f"v_cn_{iid}", value=known.get("concern", ""))


def _read_vitals(iid):
    """The vitals in the form right now, or None while a measurement is missing."""
    v = {k: st.session_state.get(f"v_{k}_{iid}")
         for k in ("hr", "bp", "rr", "sp", "t", "age", "al", "pn", "cp", "bl", "sg", "cn")}
    if None in v.values():
        return None
    return {"age": int(v["age"]), "heart_rate": int(v["hr"]), "systolic_bp": int(v["bp"]), "spo2": int(v["sp"]),
            "temp_c": float(v["t"]), "resp_rate": int(v["rr"]), "alertness": v["al"], "pain": int(v["pn"]),
            "chest_pain": int(v["cp"]), "bleeding": int(v["bl"]), "conscious": int(v["al"] != "Unresponsive"),
            "signs": sorted(v["sg"]), "concern": v["cn"].strip()}


def _close_case():
    st.session_state.pop("open_case", None)
    st.rerun()


def _send_patient(iid, vit, r, hospital, waiting):
    if _read_vitals(iid) != vit:            # a value was changed in the same moment as the click
        ui.notify("error", "The vitals were changed. Review the new rating and send again.", "case")
        return
    if ui.act(lambda S, u: ops.send_to_hospital(S, u, ui.graph(), iid, vit, r["urgency"], r["reasons"],
                                                hospital, waiting),
              f"Emergency #{iid} rated {ops.URGENCY[r['urgency']]}, going to {hospital}.", place="case"):
        s = st.session_state
        s["notice_main"] = s.pop("notice_case")
        s["case_sent"] = True


@ui.live
def _case_decision(iid):
    """Rating and hospital comparison. Live, because beds are taken and freed while the vitals are typed."""
    if st.session_state.pop("case_sent", False):
        _close_case()
    S = ui.view()
    inc = ops.get_incident(S, iid)
    ui.notice("case")
    if inc["status"] != "En route to scene":
        st.warning(f"Emergency #{iid} has already been moved on. Its status is now: {inc['status']}.")
        if st.button("Close this case"):
            _close_case()
        return
    vit = _read_vitals(iid)
    if vit is None:
        st.info("Enter the five measurements and the age to continue.")
        return
    r = triage.rate_vitals(ui.models()["vitals"], vit)
    case = ops.Case(vit, r["urgency"])
    plan = ops.plan_hospital(S, ui.graph(), inc["scene"], case)
    before = ops.URGENCY[inc["urgency1"]]
    change = ("Same as the call rating" if r["urgency"] == inc["urgency1"]
              else f"Raised from {before}" if r["urgency"] > inc["urgency1"] else f"Lowered from {before}")
    ui.rating_block(r, change)

    opt = plan["option"]
    st.markdown("##### Hospital comparison")
    ui.table([{"Hospital": h["hospital"], "Minutes from scene": f"{h['minutes']:.0f}",
               "Bed and doctor": f"{h['slot'][0]}, {h['slot'][1]}" if h["slot"] else "-",
               "Status": "Ready" if h["slot"] else f"Cannot take: {h['reason']}"} for h in plan["options"]])
    if plan["waiting"]:
        st.warning(f"No hospital has a free {case.needs_text()}. The nearest that can treat this patient is **{opt['hospital']}** "
                   f"({opt['minutes']:.0f} min). The patient will go there and wait for a bed.")
    else:
        st.markdown(f"Best choice: **{opt['hospital']}**, {opt['minutes']:.0f} min from the scene, "
                    f"**{opt['slot'][0]}** with **{opt['slot'][1]}**.")
    st.button(f"Send patient to {opt['hospital']}", type="primary", width="stretch", key=f"to_hospital_{iid}",
              on_click=_send_patient, args=(iid, vit, r, opt["hospital"], plan["waiting"]))


def _open_case():
    """The vitals form of the case chosen on the board."""
    iid = st.session_state.get("open_case")
    if iid is None:
        return
    inc = ops.get_incident(ui.view(), iid)
    title, close = st.columns([6, 1], vertical_alignment="bottom")
    title.markdown(f"#### Paramedics' report, emergency #{iid}")
    if close.button("Close", key="close_case", width="stretch"):
        _close_case()
    with st.container(border=True):
        st.html(f"{ui.esc(inc['scene'])}. Rating from the call: "
                f"{ui.urgency_text(inc['urgency1'])} ({ui.esc('; '.join(inc['reasons1']))})"
                + (f'<br><span class="meta">Caller: {ui.esc(inc["call_text"])}</span>' if inc["call_text"] else ""))
        left, right = st.columns(2)
        with left:
            _vitals_form(iid, inc["call"])
        with right:
            _case_decision(iid)


# =============================================================== Vitals taken again
def _close_patient():
    st.session_state.pop("open_patient", None)
    st.rerun()


def _recheck():
    """New vitals for a patient who is already in a hospital. Shown above the tabs, so it opens from any of them."""
    pid = st.session_state.get("open_patient")
    if pid is None:
        return
    p = ui.view()["patients"][pid]
    title, close = st.columns([6, 1], vertical_alignment="bottom")
    title.markdown(f"#### Take vitals again: {p['name']}, {p['hospital']}")
    if close.button("Close", key="close_patient", width="stretch"):
        _close_patient()
    with st.container(border=True):
        left, right = st.columns(2)
        with left:
            _vitals_form(pid, (p["case"] or {}).get("vitals", {}))
        with right:
            ui.notice("recheck")
            if p.get("readings"):
                ui.table([{"Time": x["time"], "Vitals rating": x["urgency"], "Heart": x["vitals"]["heart_rate"],
                           "BP": x["vitals"]["systolic_bp"], "Breaths": x["vitals"].get("resp_rate"),
                           "SpO2": x["vitals"]["spo2"], "Temp": x["vitals"]["temp_c"], "By": x["by"]}
                          for x in p["readings"]])
            vit = _read_vitals(pid)
            if vit is None:
                st.info("Enter the five measurements and the age to continue.")
                return
            r = triage.rate_vitals(ui.models()["vitals"], vit)
            ui.rating_block(r, f"Was {ops.URGENCY[p['urgency']]}")
            if st.button("Save the new vitals", type="primary", width="stretch"):
                if ui.act(ops.retriage, f"{p['name']} rated {ops.URGENCY[r['urgency']]}.", pid, vit, place="recheck"):
                    s = st.session_state
                    s["notice_main"] = s["notice_hospitals"] = s.pop("notice_recheck")
                    _close_patient()
                st.rerun()


@ui.live
def _alerts():
    found = ops.alerts(ui.view())
    if found:
        st.html('<div class="block" style="border-left-color:' + ui.URGENCY_COLOR[found[0][0]] + '"><b>Needs attention</b><ul>'
                + "".join(f"<li>{ui.urgency_text(u)}: {ui.esc(text)}</li>" for u, text in found[:8]) + "</ul>"
                + (f'<span class="meta">and {len(found) - 8} more</span>' if len(found) > 8 else "") + "</div>")


def _operations_tab():
    _summary()
    _alerts()
    left, right = st.columns([2, 3])
    with left:
        _call_form()
    with right:
        _map()
    _open_case()
    _board()


# =============================================================== Hospitals and beds
def _bed_card(S, hospital, bed, kind):
    pid = S["hospitals"][hospital]["beds"][bed]
    title = bed if bed.startswith(kind) else f"{bed} ({kind})"
    if pid is None:
        ui.bed_card(title, ["Free"], ui.FREE)
        return
    p = S["patients"][pid]
    who = [f"{ui.esc(p['name'])}, {ui.urgency_text(p['urgency'])}", ui.esc(p["doctor"] or "Ward team")]
    if p["status"] == "Transporting":
        ui.bed_card(title, ["Reserved for " + who[0], who[1] + ", arriving"], ui.RESERVED)
    else:
        stage = "ward stay" if p["status"] == "Admitted" else p["flow"]
        ui.bed_card(title, [who[0], f"{who[1]}, {stage}"], ui.NEUTRAL)


def _hospital_resources(S, h):
    cfg, occ = ops.HOSPITALS[h], S["hospitals"][h]
    beds = list(cfg["beds"].items())
    for row in range(0, len(beds), 4):
        for col, (bed, kind) in zip(st.columns(4), beds[row:row + 4]):
            with col:
                _bed_card(S, h, bed, kind)
    ui.table([{"Doctor": d, "Specialty": spec, "Status": "Free" if occ["doctors"][d] is None
               else f"With {S['patients'][occ['doctors'][d]]['name']}"} for d, spec in cfg["doctors"].items()])


def _patient_rows(S, patients):
    """The patients in the building, with their actions."""
    widths = [1.7, 1, 1.1, 1.2, 1.4, 1.1, 1.6, 1.2, 1.2]
    for col, title in zip(st.columns(widths), ["Patient", "Urgency", "Bed", "Doctor", "Stage", "Time left", "Condition", "", ""]):
        col.caption(title)
    for p in patients:
        with st.container(key=f"case-u{p['urgency']}-{p['pid']}"):
            c = st.columns(widths, vertical_alignment="center")
        c[0].html(f'<div style="padding-left:10px"><b>{ui.esc(p["name"])}</b></div>')
        c[1].html(ui.urgency_text(p["urgency"]))
        c[2].write(p["bed"] or "No bed yet")
        c[3].write(p["doctor"] or ("Ward team" if p["bed"] else "\\-"))
        c[4].write({"Waiting for bed": "Waiting for a bed", "Admitted": "Ward stay"}.get(p["status"], p["flow"]))
        est = ops.stay_estimate(p["flow"]) if p["status"] == "In ER" else None
        c[5].write(f"about {est['minutes']:.0f} min" if est else "\\-")
        c[6].write("  \n".join(_condition(S, p)) or "No vitals yet")
        with c[7].popover("Next step", width="stretch"):
            _patient_buttons(S, p, "hospitals")
        c[8].button("Discharge", key=f"dis_{p['pid']}", on_click=ui.act, width="stretch",
                    args=(ops.discharge, f"{p['name']} discharged.", p["pid"]), kwargs={"place": "hospitals"})


def _hospitals_overview(S):
    rows = []
    for h in ops.HOSPITALS:
        free, total, icu = ops.hospital_free_counts(S, h)
        docs = S["hospitals"][h]["doctors"].values()
        rows.append({"Hospital": h, "Beds free": f"{free} / {total}", "ICU beds free": icu,
                     "Doctors free": f"{sum(d is None for d in docs)} / {len(docs)}",
                     "Incoming": len(ops.patient_queue(S, h, "Transporting")),
                     "Waiting for a bed": len(ops.patient_queue(S, h, "Waiting for bed"))})
    ui.table(rows)


@ui.live
def _hospitals_tab():
    S = ui.view()
    ui.notice("hospitals")
    _hospitals_overview(S)
    st.caption("Staff confirm every step in the ER: triage, waiting, consultation, treatment, billing, then discharge or "
               "admission to a ward. The time left is an estimate from the usual patient flow.")
    for tab, h in zip(st.tabs(list(ops.HOSPITALS)), ops.HOSPITALS):
        with tab:
            st.markdown("#### Patients")
            patients = ops.patient_queue(S, h, *ops.IN_HOSPITAL)
            if patients:
                _patient_rows(S, patients)
            else:
                st.info("No patients right now.")
            st.markdown("#### Beds and doctors")
            _hospital_resources(S, h)


# =============================================================== Records
@ui.live
def _records_tab():
    S = ui.view()
    st.markdown("#### All emergencies")
    ui.table([_incident_row(i) for i in reversed(S["incidents"][-200:])], "No emergencies yet.")
    iid = st.number_input("Show the timeline of emergency number", min_value=101, value=None, step=1,
                          placeholder="e.g. 101", key="record_timeline")
    if iid is not None:
        try:
            ui.timeline(ops.get_incident(S, iid))
        except ValueError as e:
            st.info(str(e))
    left, right = st.columns([2, 3])
    with left:
        st.markdown("#### Ambulance fleet")
        ui.table([{"Unit": u, "Station": a["station"], "Status": a["status"],
                   "Emergency": f"#{a['incident']}" if a["incident"] else "-"} for u, a in S["ambulances"].items()])
    with right:
        st.markdown("#### Activity log")
        ui.table([{"Time": t, "Event": text} for t, text in reversed(S["log"])])


def _incident_row(i):
    return {"No.": f"#{i['id']}", "Time": i["time"], "Location": i["scene"], "Status": i["status"],
            "Call rating": i["urgency1"], "Current rating": i["urgency"], "Ambulance": i["unit"],
            "Hospital": i["hospital"], "Bed": i["bed"], "Doctor": i["doctor"]}


# =============================================================== Planning tools
def _surge_defaults():
    rows = []
    for i, plan in enumerate(adv.ER_LABELS["max1"]):
        for j, surge in enumerate(adv.ER_LABELS["min"]):
            n, d = adv.ER_SURGE_TREE[i][j]
            rows.append({"Resource plan": plan, "If this surge hits": surge, "Add nurses": n, "Add a doctor": d})
    return pd.DataFrame(rows)


def _surge_tab():
    st.write("Decide how to split resources **before** a surge. Assume the surge hits where it hurts most. "
             "Enter how many of 100 critical patients you expect to save in each case (edit the table), and the "
             "planner shows which plan is safest.")
    edited = st.data_editor(_surge_defaults(), key="surge_editor", hide_index=True, width="stretch",
                            disabled=["Resource plan", "If this surge hits"],
                            column_config={c: st.column_config.NumberColumn(min_value=0, max_value=100, step=1)
                                           for c in ("Add nurses", "Add a doctor")})
    st.button("Reset numbers", on_click=lambda: st.session_state.pop("surge_editor", None))
    edited = edited.fillna(0)
    tree = [[[int(r["Add nurses"]), int(r["Add a doctor"])]
             for _, r in edited[edited["Resource plan"] == plan].iterrows()] for plan in adv.ER_LABELS["max1"]]
    best_i, val, per = adv.best_allocation(tree)
    worst = [adv.ER_LABELS["min"][int(np.argmin([max(x) for x in sub]))] for sub in tree]
    st.success(f"Safest plan: **{adv.ER_LABELS['max1'][best_i]}**. Even in the worst surge it saves at least "
               f"**{val} of 100** critical patients.")
    st.dataframe(pd.DataFrame({"Resource plan": adv.ER_LABELS["max1"], "Worst surge for this plan": worst,
                               "Patients saved per 100 (guaranteed)": per}), hide_index=True, width="stretch")
    st.bar_chart(pd.Series(per, index=adv.ER_LABELS["max1"], name="Guaranteed saved per 100"), horizontal=True)


def _station_tab():
    c1, c2 = st.columns(2)
    k = c1.slider("How many new stations?", 2, 8, 3, key="plan_k")
    high = c2.checkbox("Plan for high-urgency incidents only", key="plan_high")
    km, sub = ui.station_sites(k, high)
    centers = km.cluster_centers_
    cur = np.array([city.coords(s) for s in city.nodes_of_kind("station")])
    pts = sub[["x_km", "y_km"]].values
    before, after = ml.avg_distance_to_nearest(pts, cur), ml.avg_distance_to_nearest(pts, centers)
    m = st.columns(3)
    m[0].metric("Avg distance to nearest station now", f"{before:.2f} km")
    m[1].metric("With suggested stations", f"{after:.2f} km", f"{after - before:+.2f} km", delta_color="inverse")
    m[2].metric("Past incidents used", len(sub))
    left, right = st.columns([3, 1.4])
    left.plotly_chart(ui.city_map(extra_points=sub, centers=centers, height=470), width="stretch")
    sites = []
    for n, (x, y) in enumerate(centers, 1):
        near = min(city.NODES, key=lambda nd: np.hypot(city.coords(nd)[0] - x, city.coords(nd)[1] - y))
        sites.append({"Site": f"New station {n}", "Near": near, "x, y (km)": f"{x:.1f}, {y:.1f}"})
    right.markdown("**Suggested sites**")
    right.dataframe(pd.DataFrame(sites), hide_index=True, width="stretch")
    with st.expander("How many stations are worth it?"):
        st.line_chart(ui.station_elbow())
        st.caption("Look for the bend: after it, extra stations barely reduce the distance.")


def _response_tab():
    reg = ui.regression()
    G = ui.graph()
    c = st.columns(5)
    station = c[0].selectbox("Station", city.nodes_of_kind("station"), key="rt_station")
    place = c[1].selectbox("Location", AREAS, index=AREAS.index("Lakeside"), key="rt_place")
    traffic = c[2].slider("Traffic", 0.0, 1.0, 0.5, 0.05, key="rt_traffic")
    urg = c[3].selectbox("Urgency", [0, 1, 2], index=2, format_func=lambda i: ops.URGENCY[i], key="rt_urg")
    hour = c[4].slider("Hour of day", 0, 23, 12, key="rt_hour")
    pred = ops.predict_response(reg, station, place, traffic, urg, hour)
    route = ops.run_search(city.with_traffic(G, traffic), station, place)
    m = st.columns(3)
    m[0].metric("Predicted response time", f"{pred:.1f} min")
    m[1].metric("Fastest route in this traffic", f"{route.cost:.0f} min")
    m[2].metric("Straight-line distance", f"{city.euclid_km(station, place):.1f} km")
    sweep = pd.DataFrame({"Traffic": np.linspace(0, 1, 11)})
    sweep["Predicted response (min)"] = [ops.predict_response(reg, station, place, t, urg, hour)
                                         for t in sweep["Traffic"]]
    st.line_chart(sweep.set_index("Traffic"))
    st.caption("How the predicted response time grows as traffic gets worse.")


KINDS = {"High, needs ICU": (5, True), "High": (4, False), "Medium": (3, False), "Low": (2, False)}


def _mass_tab():
    st.write("Many patients from one place: enter how many of each kind, and the planner finds a bed and doctor for as "
             "many as possible, sickest first, using what is free right now. Nothing is reserved.")
    scene = st.selectbox("Where did it happen?", AREAS, index=AREAS.index("Highway Junction"), key="mass_scene")
    start = pd.DataFrame({"Doctor needed": ["Trauma", "Cardiology", "Neurology", "General"],
                          "High, needs ICU": [1, 0, 0, 0], "High": [2, 0, 1, 0], "Medium": [1, 1, 0, 0],
                          "Low": [0, 0, 0, 3]})
    table = st.data_editor(start, key="mass_editor", hide_index=True, width="stretch", disabled=["Doctor needed"],
                           column_config={k: st.column_config.NumberColumn(min_value=0, max_value=10, step=1)
                                          for k in KINDS}).fillna(0)
    patients = []
    for kind, (severity, icu) in KINDS.items():
        for _, row in table.iterrows():
            for _ in range(int(row[kind])):
                patients.append((f"P{len(patients) + 1}", severity, icu, row["Doctor needed"]))
    if not patients:
        st.info("Enter at least one patient.")
        return
    rows, left, result = ops.plan_mass_casualty(ui.view(), ui.graph(), scene, patients)
    info = {p[0]: p for p in patients}
    urgency = {5: 2, 4: 2, 3: 1, 2: 0}
    st.markdown(f"**{len(rows)} of {len(patients)}** patients can get a bed and doctor now.")
    ui.table([{"Patient": r["id"], "Urgency": urgency[info[r["id"]][1]], "Doctor needed": info[r["id"]][3],
               "Hospital": r["hospital"], "Bed": r["bed"], "Doctor": r["doctor"], "Minutes": f"{r['minutes']:.0f}"}
              for r in rows], "No bed is free for these patients.")
    if left:
        st.markdown("**Have to wait or go to another city**")
        ui.table([{"Patient": p[0], "Urgency": urgency[p[1]], "Needs": ("ICU bed, " if p[2] else "") + p[3] + " doctor"}
                  for p in left])
    if result:
        st.caption(f"Solved as a constraint problem: {result.nodes} choices tried, {result.backtracks} taken back.")


def _models_tab():
    st.write("Five kinds of model learned the vitals rating from the same generated past cases and were tested on cases "
             "they had not seen. They give the second opinion. The written rules decide.")
    ui.table([{"Model": name, "Same rating as the rules": f"{r['accuracy']:.1%}", "High cases found": f"{r['high_recall']:.1%}",
               "Average score (F1)": f"{r['macro_f1']:.2f}"} for name, r in ui.model_results().items()])
    st.caption("High cases found matters most: a missed High case is the most dangerous mistake.")


@st.fragment
def _planning_tab():
    st.caption("What-if tools. Nothing here changes a real case.")
    t1, t2, t3, t4, t5 = st.tabs(["Surge planner", "Mass-casualty planner", "Station planner",
                                  "Response-time estimator", "Model comparison"])
    with t1:
        _surge_tab()
    with t2:
        _mass_tab()
    with t3:
        _station_tab()
    with t4:
        _response_tab()
    with t5:
        _models_tab()


# =============================================================== The console
@ui.live
def _clock():
    S = ui.view()
    skipped = int(S["offset"])
    st.markdown(f"Time **{ops.fmt_clock(ops.now_min(S))}**" + (f" ({skipped} min skipped)" if skipped else ""))


def console_page():
    title, clock, speed, out = st.columns([5, 1.6, 1.3, 1], vertical_alignment="center")
    with title:
        ui.page_header("Command center", f"Signed in as {ui.user()['name']}")
    with clock:
        _clock()
    speed.button("Speed up 15 min", on_click=ui.act, args=(ops.speed_up, "Time skipped ahead by 15 minutes."),
                 width="stretch", help="Skip ahead 15 minutes, for testing. Waiting times grow, but no patient is moved.")
    out.button("Sign out", on_click=st.session_state.clear, width="stretch")

    with st.container():        # always there, so opening it does not reset the tabs
        _recheck()
    t1, t2, t3, t4 = st.tabs(["Operations", "Hospitals and beds", "Records", "Planning tools"])
    with t1:
        _operations_tab()
    with t2:
        _hospitals_tab()
    with t3:
        _records_tab()
    with t4:
        _planning_tab()
    st.caption("Decision support only. Final decisions rest with medical staff.")
