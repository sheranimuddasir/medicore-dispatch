"""Tests of the pipeline, the triage reasoning and the sign-in (no browser needed).

    python test_pipeline.py

Uses a temporary folder for the state and the account, so data/ is never touched.
"""
import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import auth
import city
import data_gen
import fuzzy
import hmm
import ml
import ops
import rules
import search
import triage

GRAPH = city.build_graph()
REG = ml.train_regression(data_gen.make_incidents())["Linear Regression"]["model"]
CALL = {"age": 58, "conscious": 1, "breathing_normal": 1, "chest_pain": 1, "bleeding_level": 0}
VITALS = {"age": 58, "heart_rate": 95, "systolic_bp": 130, "spo2": 96, "temp_c": 37.0,
          "chest_pain": 1, "bleeding": 0, "conscious": 1}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for module, name, file in ((ops, "STATE_FILE", "state.json"), (auth, "USERS_FILE", "users.json")):
            self.addCleanup(setattr, module, name, getattr(module, name))
            setattr(module, name, Path(self.tmp.name) / file)
        self.S = ops.load_state()

    admin = {"username": "tester", "name": "tester", "role": "admin"}

    def call(self, urgency=2, scene="Market"):
        return ops.create_call(self.S, self.admin, call=CALL, call_text="", scene=scene,
                               urgency=urgency, reasons=["test"])

    def dispatch(self, iid):
        inc = ops.get_incident(self.S, iid)
        amb = ops.plan_ambulance(self.S, GRAPH, REG, inc["scene"], inc["urgency"])
        ops.dispatch_ambulance(self.S, self.admin, GRAPH, REG, iid, amb["unit"] if amb else "A-1")
        return inc

    def send(self, iid, vitals=VITALS, urgency=2):
        inc = ops.get_incident(self.S, iid)
        plan = ops.plan_hospital(self.S, GRAPH, inc["scene"], ops.Case(vitals, urgency))
        ops.send_to_hospital(self.S, self.admin, GRAPH, iid, vitals, urgency, ["test"],
                             plan["option"]["hospital"], plan["waiting"])
        return inc

    def in_er(self, vitals=VITALS, urgency=2):
        """A patient taken all the way to the hospital."""
        iid = self.call()
        self.dispatch(iid)
        inc = self.send(iid, vitals, urgency)
        ops.arrive(self.S, self.admin, iid)
        return inc

    def held(self):
        """Everything in use: ambulances, beds and doctors."""
        return ({u for u, a in self.S["ambulances"].items() if a["status"] != "Available"},
                {(h, x, p) for h, o in self.S["hospitals"].items() for k in o for x, p in o[k].items() if p})


class Pipeline(Base):
    def test_call_to_discharge(self):
        start = self.held()
        iid = self.call()
        inc = ops.get_incident(self.S, iid)
        self.assertEqual((inc["status"], inc["unit"], inc["scene_route"]), (ops.AWAITING, None, []))
        self.assertEqual(self.held(), start)
        self.assertEqual([i["id"] for i in ops.queue(ops.snapshot(self.S, self.admin), ops.AWAITING)], [iid])
        self.dispatch(iid)
        self.assertEqual(inc["status"], "En route to scene")
        self.send(iid)
        self.assertEqual(inc["status"], "Transporting")
        ops.arrive(self.S, self.admin, iid)
        self.assertEqual(inc["status"], "In ER")
        ops.discharge(self.S, self.admin, inc["patient"])
        self.assertEqual(inc["status"], "Discharged")
        self.assertEqual(self.held(), start)
        self.assertEqual([x["by"] for x in inc["timeline"]], ["tester"] * 5)
        saved = json.loads(ops.STATE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(saved["incidents"][0]["status"], "Discharged")

    def test_queue_order(self):
        ids = [self.call(u) for u in (0, 2, 1, 2)]
        self.assertEqual([i["id"] for i in ops.queue(self.S, ops.AWAITING)], [ids[1], ids[3], ids[2], ids[0]])

    def test_no_free_ambulance(self):
        for _ in ops.FLEET:
            self.dispatch(self.call())
        iid = self.call()
        with self.assertRaisesRegex(ValueError, "No ambulance is free"):
            self.dispatch(iid)
        self.assertEqual(ops.get_incident(self.S, iid)["status"], ops.AWAITING)
        self.assertEqual(ops.summary(self.S)["awaiting"], 1)

    def test_changed_plans_are_refused(self):
        a, b = self.call(), self.call()
        seen = ops.plan_ambulance(self.S, GRAPH, REG, "Market", 2)["unit"]
        self.dispatch(a)
        with self.assertRaisesRegex(ValueError, "plan for emergency"):
            ops.dispatch_ambulance(self.S, self.admin, GRAPH, REG, b, seen)
        self.assertIsNone(ops.get_incident(self.S, b)["unit"])
        before = self.held()
        with self.assertRaisesRegex(ValueError, "Beds have changed"):
            ops.send_to_hospital(self.S, self.admin, GRAPH, a, VITALS, 2, [], "nowhere", False)
        self.assertEqual(self.held(), before)

    def test_waiting_for_bed(self):
        waiting = []
        for _ in range(12):         # cardiology patients until no hospital can take one
            iid = self.call()
            self.dispatch(iid)
            inc = self.send(iid)
            ops.arrive(self.S, self.admin, iid)
            if inc["status"] == "Waiting for bed":
                waiting.append(inc)
        self.assertGreaterEqual(len(waiting), 2)
        first, second = waiting[:2]
        ops.discharge(self.S, self.admin, second["patient"])          # leaves without ever having a bed
        self.assertEqual(second["status"], "Discharged")
        in_beds = [p for p in self.S["patients"].values()
                   if p["hospital"] == first["hospital"] and p["status"] == "In ER"]
        for p in in_beds:           # free the beds one by one until the waiting patient gets one
            if first["status"] == "Waiting for bed":
                ops.discharge(self.S, self.admin, p["pid"])
        self.assertEqual(first["status"], "In ER")
        self.assertEqual(first["timeline"][-1]["by"], "System")

    def test_time_alone_moves_nobody(self):
        inc = self.in_er()
        beds = self.held()
        for _ in range(40):
            ops.speed_up(self.S, self.admin)
        self.assertEqual((inc["status"], self.held()), ("In ER", beds))

    def test_staff_confirm_each_stage(self):
        inc = self.in_er()
        pid, S = inc["patient"], self.S
        with self.assertRaisesRegex(ValueError, "cannot go"):
            ops.move_stage(S, self.admin, pid, "Triage", "Billing")
        ops.move_stage(S, self.admin, pid, "Triage", "Consultation")
        with self.assertRaisesRegex(ValueError, "already been moved on"):
            ops.move_stage(S, self.admin, pid, "Triage", "Waiting")
        ops.move_stage(S, self.admin, pid, "Consultation", "Treatment")
        doctor, bed = inc["doctor"], inc["bed"]
        ops.move_stage(S, self.admin, pid, "Treatment", "Admitted")
        self.assertEqual(inc["status"], "Admitted")
        self.assertTrue(inc["bed"].startswith("Ward"))              # the ER bed and the doctor are free again
        occ = S["hospitals"][inc["hospital"]]
        self.assertEqual((occ["beds"][bed], occ["doctors"][doctor]), (None, None))
        ops.discharge(S, self.admin, pid)
        self.assertNotIn(pid, occ["beds"].values())

    def test_long_wait_moves_up_but_never_past_high(self):
        low = self.call(0)
        for _ in range(4):
            ops.speed_up(self.S, self.admin)
        medium, high = self.call(1), self.call(2)
        self.assertEqual([i["id"] for i in ops.queue(self.S, ops.AWAITING)], [high, low, medium])
        self.assertIn(f"#{low} has waited 60 min", ops.alerts(self.S)[0][1])

    def test_retriage(self):
        inc = self.in_er(dict(VITALS, chest_pain=0, bleeding=1), 1)
        pid, p = inc["patient"], self.S["patients"][inc["patient"]]
        self.assertIsNone(ops.trend(p))
        worse = dict(VITALS, chest_pain=0, bleeding=1, systolic_bp=80, resp_rate=30)
        ops.retriage(self.S, self.admin, pid, worse)
        ops.retriage(self.S, self.admin, pid, worse)
        self.assertEqual((inc["urgency"], p["urgency"], ops.trend(p)), (2, 2, "Critical"))
        self.assertTrue(p["bed"].startswith("ICU"))
        self.assertEqual(sum(x == pid for o in self.S["hospitals"].values() for x in o["beds"].values()), 1)
        ops.speed_up(self.S, self.admin)
        self.assertTrue(any("take them again" in text for _, text in ops.alerts(self.S)))

    def test_never_waits_where_nobody_can_help(self):
        for o in self.S["hospitals"].values():                      # everything is taken
            for kind in o.values():
                kind.update({k: "IN-1" for k in kind})
        stroke = ops.Case(dict(VITALS, chest_pain=0, conscious=0), 2)
        plan = ops.plan_hospital(self.S, GRAPH, "Suburb North", stroke)     # North Clinic is nearest, but has no ICU
        self.assertTrue(plan["waiting"])
        self.assertNotEqual(plan["option"]["hospital"], "North Clinic")
        self.assertEqual(min(plan["options"], key=lambda o: o["minutes"])["hospital"], "North Clinic")

    def test_transfer(self):
        S = self.S
        S["hospitals"]["Central Hospital"]["doctors"]["Dr. Ahmed"] = "IN-1"
        waiting = []
        while not waiting:                                          # fill cardiology until somebody waits
            inc = self.in_er()
            waiting = [inc] if inc["status"] == "Waiting for bed" else []
        p = S["patients"][inc["patient"]]
        self.assertIsNone(ops.plan_transfer(S, GRAPH, p))
        there = next(h for h in ("East Medical", "North Clinic") if h != p["hospital"])
        kinds = ops.HOSPITALS[there]
        S["hospitals"][there]["beds"]["ER-2"] = None                # a place opens in another hospital
        doc = next(d for d, spec in kinds["doctors"].items() if spec == "Cardiology")
        S["hospitals"][there]["doctors"][doc] = None
        option, _ = ops.plan_transfer(S, GRAPH, p)
        self.assertEqual(option["hospital"], there)
        ops.transfer(S, self.admin, GRAPH, p["pid"], there)
        self.assertEqual((inc["status"], inc["hospital"]), ("Transporting", there))
        with self.assertRaisesRegex(ValueError, "between hospitals"):
            ops.cancel(S, self.admin, inc["id"])
        ops.arrive(S, self.admin, inc["id"])
        self.assertEqual((inc["status"], self.held()[0]), ("In ER", set()))

    def test_mass_casualty(self):
        before = json.dumps(self.S)
        people = [(f"P{n}", 4, False, "Trauma") for n in range(6)] + [("Q", 5, True, "Neurology"), ("R", 2, False, "General")]
        rows, left, _ = ops.plan_mass_casualty(self.S, GRAPH, "Market", people)
        self.assertEqual(len({(r["hospital"], r["bed"]) for r in rows}), len(rows))
        self.assertEqual(len({r["doctor"] for r in rows}), len(rows))
        self.assertEqual({p[3] for p in left}, {"Trauma"})
        self.assertEqual(sum(r["id"].startswith("P") for r in rows), 3)     # three trauma doctors are free
        self.assertEqual(json.dumps(self.S), before)

    def test_old_state_is_set_aside(self):
        ops.STATE_FILE.write_text('{"version": 2}', encoding="utf-8")
        self.assertEqual(ops.load_state()["version"], ops.STATE_VERSION)
        self.assertTrue(ops.STATE_FILE.with_name("state.old.json").exists())


class Clock(unittest.TestCase):
    def test_time_zone(self):
        for zone, clock in (("Asia/Karachi", "05:00"), ("UTC", "00:00")):
            with mock.patch.dict(os.environ, {"MEDICORE_TIMEZONE": zone}):
                self.assertEqual(ops.fmt_clock(0), clock)
                self.assertEqual(ops.local_hour({"offset": -ops.now_min({})}), int(clock[:2]))
        own = ops.datetime.fromtimestamp(0).strftime("%H:%M")
        for zone in ("", "No/Such"):
            with mock.patch.dict(os.environ, {"MEDICORE_TIMEZONE": zone}):
                self.assertEqual(ops.fmt_clock(0), own)


class Cancelling(Base):
    def test_each_stage(self):
        start = self.held()
        for stage in range(3):
            with self.subTest(stage=stage):
                iid = self.call()
                if stage > 0:
                    self.dispatch(iid)
                if stage > 1:
                    self.send(iid)
                ops.cancel(self.S, self.admin, iid)
                self.assertEqual(ops.get_incident(self.S, iid)["status"], "Cancelled")
                self.assertEqual(self.held(), start)

    def test_too_late(self):
        iid = self.call()
        self.dispatch(iid)
        self.send(iid)
        ops.arrive(self.S, self.admin, iid)
        with self.assertRaisesRegex(ValueError, "In ER"):
            ops.cancel(self.S, self.admin, iid)


class SignedIn(Base):
    def test_everything_needs_the_admin(self):
        waiting, enroute, moving = self.call(), self.call(), self.call()
        self.dispatch(enroute)
        self.dispatch(moving)
        self.send(moving)
        S = self.S
        actions = [
            lambda u: ops.create_call(S, u, call=CALL, call_text="", scene="Market", urgency=0, reasons=[]),
            lambda u: ops.dispatch_ambulance(S, u, GRAPH, REG, waiting, "A-1"),
            lambda u: ops.send_to_hospital(S, u, GRAPH, enroute, VITALS, 2, [], "North Clinic", False),
            lambda u: ops.arrive(S, u, moving),
            lambda u: ops.discharge(S, u, "IN-1"),
            lambda u: ops.cancel(S, u, waiting),
            lambda u: ops.speed_up(S, u),
            lambda u: ops.move_stage(S, u, "IN-1", "Treatment", "Billing"),
            lambda u: ops.retriage(S, u, "IN-1", VITALS),
            lambda u: ops.transfer(S, u, GRAPH, "IN-1", "East Medical"),
            lambda u: ops.snapshot(S, u),
        ]
        before = json.dumps(S, default=str)
        for n, action in enumerate(actions):
            for u in (None, {}, {"role": None}, {"username": "x", "role": "doctor"}):
                with self.subTest(action=n, user=u), self.assertRaises(ops.NotAllowed):
                    action(u)
        self.assertEqual(json.dumps(S, default=str), before)

    def test_snapshot_is_a_copy(self):
        iid = self.call()
        ops.snapshot(self.S, self.admin)["incidents"][0]["status"] = "changed"
        self.assertEqual(ops.get_incident(self.S, iid)["status"], ops.AWAITING)


class SeveralWindows(Base):
    def race(self, action, n=8):
        """Run the same action from n threads at once. Returns (successes, errors)."""
        results, gate = [], threading.Barrier(n)

        def run():
            gate.wait()
            try:
                results.append(("ok", action()))
            except Exception as e:          # anything but ValueError is a crash and fails the test
                results.append((type(e), str(e)))
        threads = [threading.Thread(target=run) for _ in range(n)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        good = [r for r in results if r[0] == "ok"]
        bad = [r for r in results if r[0] != "ok"]
        self.assertEqual({r[0] for r in bad} - {ValueError}, set(), bad)
        return good, bad

    def test_same_case(self):
        iid = self.call()
        inc = ops.get_incident(self.S, iid)
        unit = ops.plan_ambulance(self.S, GRAPH, REG, "Market", 2)["unit"]
        good, bad = self.race(lambda: ops.dispatch_ambulance(self.S, self.admin, GRAPH, REG, iid, unit))
        self.assertEqual((len(good), len(bad)), (1, 7))
        self.assertIn("already been moved on", bad[0][1])
        self.assertEqual(self.held()[0], {unit})

        opt = ops.plan_hospital(self.S, GRAPH, "Market", ops.Case(VITALS, 2))["option"]
        beds = len(self.held()[1])
        good, bad = self.race(lambda: ops.send_to_hospital(self.S, self.admin, GRAPH, iid, VITALS, 2, [],
                                                           opt["hospital"], False))
        self.assertEqual((len(good), len(bad)), (1, 7))
        self.assertEqual(len(self.held()[1]), beds + 2)         # one bed and one doctor
        good, _ = self.race(lambda: ops.arrive(self.S, self.admin, iid))
        self.assertEqual(len(good), 1)
        good, _ = self.race(lambda: ops.discharge(self.S, self.admin, inc["patient"]))
        self.assertEqual(len(good), 1)

    def test_same_ambulance_for_two_calls(self):
        ids = iter([self.call() for _ in range(8)])
        unit = ops.plan_ambulance(self.S, GRAPH, REG, "Market", 2)["unit"]
        good, _ = self.race(lambda: ops.dispatch_ambulance(self.S, self.admin, GRAPH, REG,
                                                           next(ids), unit))
        self.assertEqual(len(good), 1)
        self.assertEqual(sum(i["unit"] == unit for i in self.S["incidents"]), 1)


class Reasoning(unittest.TestCase):
    def rate(self, **kw):
        return triage.vitals_rules(dict(VITALS, age=30, chest_pain=0, heart_rate=75, systolic_bp=120, spo2=98,
                                        resp_rate=16) | kw)

    def test_limits_follow_age(self):
        baby = dict(age=0, heart_rate=140, systolic_bp=80, resp_rate=40)
        self.assertEqual(self.rate(**baby)[0], 0)
        self.assertEqual(self.rate(**(baby | {"age": 30}))[0], 2)
        self.assertEqual(self.rate(age=8, systolic_bp=80)[0], 2)

    def test_new_signs(self):
        for change, urgency in (({"resp_rate": 30}, 2), ({"resp_rate": 22}, 1), ({"alertness": "Confused"}, 2),
                                ({"pain": 9}, 1), ({"signs": ["stroke_signs"]}, 2), ({"signs": ["pregnant"]}, 1),
                                ({"signs": ["pregnant"], "bleeding": 1}, 2), ({}, 0)):
            with self.subTest(change):
                self.assertEqual(self.rate(**change)[0], urgency)

    def test_staff_concern_raises_one_level(self):
        for base, urgency in (({}, 1), ({"bleeding": 1}, 2), ({"spo2": 85}, 2)):
            level, reasons = self.rate(**base, concern="looks grey")
            self.assertEqual(level, urgency)
            if base != {"spo2": 85}:
                self.assertIn("Staff concern: looks grey", reasons)

    def test_both_directions_agree(self):
        for facts in ({"unconscious"}, {"bleeding"}, {"bleeding", "unstable"}, {"chest_pain", "oxygen_low"},
                      {"pregnant", "bleeding"}, {"fever"}, set()):
            known, _ = rules.forward_chain(facts)
            for goal in ("urgency_high", "urgency_medium"):
                self.assertEqual(goal in known, rules.backward_chain(goal, facts) is not None, (facts, goal))

    def test_rules_decide_not_the_models(self):
        class Always:
            def predict(self, X):
                return [0]
        r = triage.rate_vitals({"x": Always()}, dict(VITALS, resp_rate=16, spo2=80))
        self.assertEqual((r["urgency"], r["agree"], r["opinions"]), (2, 0, {"x": 0}))
        self.assertTrue(r["proof"][-1].endswith("THEN urgency high"))

    def test_trend_ignores_one_odd_reading(self):
        self.assertEqual(hmm.viterbi([0, 2, 0])[-1], "Stable")
        self.assertEqual(hmm.viterbi([0, 1, 1])[-1], "Unstable")

    def test_priority_never_falls_while_waiting(self):
        for u in ops.URGENCY:
            got = [fuzzy.priority(u, x / 20) for x in range(45)]
            self.assertTrue(all(b >= a - 2 for a, b in zip(got, got[1:])), (u, got))

    def test_traffic_keeps_the_best_route(self):
        for t in (0, 0.5, 1):
            g = city.with_traffic(GRAPH, t)
            for a in city.nodes_of_kind("station"):
                for b in city.NODES:
                    self.assertAlmostEqual(search.astar(g, a, b).cost, search.ucs(g, a, b).cost)


class Account(Base):
    PASSWORD = "correct horse"

    def test_create_and_sign_in(self):
        self.assertFalse(auth.admin_exists())
        self.assertIsNone(auth.authenticate("sara", self.PASSWORD))
        self.assertTrue(ops.is_admin(auth.create_admin(" Sara ", self.PASSWORD)))
        self.assertTrue(auth.admin_exists())
        self.assertTrue(ops.is_admin(auth.authenticate("sara", self.PASSWORD)))
        self.assertIsNone(auth.authenticate("sara", self.PASSWORD + "x"))
        self.assertIsNone(auth.authenticate("other", self.PASSWORD))
        self.assertNotIn(self.PASSWORD, auth.USERS_FILE.read_text(encoding="utf-8"))

    def test_only_one_account(self):
        auth.create_admin("sara", self.PASSWORD)
        with self.assertRaisesRegex(ValueError, "already exists"):
            auth.create_admin("other", self.PASSWORD)
        self.assertIsNone(auth.authenticate("other", self.PASSWORD))

    def test_weak_input_is_refused(self):
        for name, password in (("", self.PASSWORD), ("sara", "short")):
            with self.assertRaises(ValueError):
                auth.create_admin(name, password)
        self.assertFalse(auth.admin_exists())

    def test_older_accounts_no_longer_work(self):
        auth.USERS_FILE.write_text(json.dumps({"admin": {"name": "x", "role": "admin", "salt": "00", "hash": "00"}}),
                                   encoding="utf-8")
        self.assertFalse(auth.admin_exists())

    def test_account_from_settings(self):
        auth.create_admin("Sara", self.PASSWORD)
        lines = dict(line.split(" = ") for line in auth.settings_text().splitlines())
        settings = {k: json.loads(v) for k, v in lines.items()}
        auth.USERS_FILE.unlink()                                    # a server that lost its files
        self.assertFalse(auth.admin_exists())
        with mock.patch.dict(os.environ, settings):
            self.assertTrue(ops.is_admin(auth.authenticate("sara", self.PASSWORD)))
            self.assertIsNone(auth.authenticate("sara", "wrong password"))
            with self.assertRaisesRegex(ValueError, "already exists"):
                auth.create_admin("thief", self.PASSWORD)
            for name in settings:                                   # half an account must not open the setup
                with mock.patch.dict(os.environ, {name: ""}), self.assertRaisesRegex(ValueError, "not complete"):
                    auth.admin_exists()

    def test_damaged_file_is_reported(self):
        for text in ("{broken", "[]", '{"account": {}}'):
            auth.USERS_FILE.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                auth.create_admin("sara", self.PASSWORD)
            self.assertEqual(auth.USERS_FILE.read_text(encoding="utf-8"), text)


class Style(unittest.TestCase):
    def test_no_symbols_or_pills(self):
        root = Path(__file__).resolve().parent
        for f in [*root.glob("*.py"), *root.glob("*.md"), *root.glob("*.bat")]:
            if f.name == Path(__file__).name:
                continue
            text = f.read_text(encoding="utf-8")
            # Plain ASCII everywhere, apart from the degree sign.
            self.assertEqual(set(re.findall(r"[^\x00-\x7f]", text)) - {"\u00b0"}, set(), f.name)
            self.assertNotRegex(text, r"urgency_pill|\bpill\b", f.name)


if __name__ == "__main__":
    unittest.main()
