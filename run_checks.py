"""Console checks: prints how each part of the system performs (no browser needed).

    python run_checks.py
"""
import numpy as np

import adversarial as adv
import city
import csp
import data_gen
import fuzzy
import hmm
import markov as mk
import ml
import rules
import search
import triage


def head(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


g = city.build_graph()
df = data_gen.make_incidents()

head("Data")
print(f"{len(city.NODES)} places, {len(city.EDGES)} roads, {len(df)} past incidents")
print("Urgency mix on scene:", {triage.URGENCY_NAMES[k]: f"{v:.0%}" for k, v in
                                df.urgency.value_counts(normalize=True).sort_index().items()})

head("Routes: Station A to Lakeside (all methods)")
print(f"{'Method':22s}{'Minutes':>8s}{'Searched':>10s}  Route")
for r in search.compare_all(g, "Station A", "Lakeside"):
    print(f"{r.algorithm:22s}{r.cost:>8}{r.expanded:>10}  {' > '.join(r.path)}")

head("Bed and doctor assignment")
pts = csp.make_patients()
for r in csp.compare(pts):
    print(f"{r.strategy:28s} solved={r.solved} backtracks={r.backtracks} nodes={r.nodes}")
print(csp.solve(pts).assignment)

head("Surge planning")
best, val, per = adv.best_allocation()
print("Safest plan:", adv.ER_LABELS["max1"][best], "- guaranteed", val, "of 100;", per)

head("Patient flow")
a = mk.absorbing_analysis()
print("Expected minutes in the ER from triage:", round(a["expected_minutes"]["Triage"], 1))
print("Way out:", {k: round(float(v), 3) for k, v in a["absorb_probs"]["Triage"].items()})

head("Triage: second opinion compared with the written rules")
r = ml.train_call_tree(df)
print(f"{'Call: Decision tree':24s} same rating={r['accuracy']:.3f}  High cases found={r['high_recall']:.3f}")
for name, r in ml.train_all(df).items():
    print(f"{'Vitals: ' + name:24s} same rating={r['accuracy']:.3f}  High cases found={r['high_recall']:.3f}")

head("Rule engine")
facts = {"chest_pain": "", "oxygen_low": ""}
print("Facts:", ", ".join(facts))
print("Forward chaining finds:", ", ".join(c for _, c in rules.forward_chain(facts)[1]))
print("Backward chaining proves urgency_high:")
for step in rules.backward_chain("urgency_high", facts):
    print("  ", rules.readable(step))

head("Waiting and worsening")
print("Queue priority of a Medium case at 0, 50, 100, 150, 200% of its limit:",
      [round(fuzzy.priority("Medium", x / 2)) for x in range(5)])
print("Readings Low, Medium, Medium:", " > ".join(hmm.viterbi([0, 1, 1])))
print("Readings Low, High, Low:     ", " > ".join(hmm.viterbi([0, 2, 0])))

head("Response time")
for k, v in ml.train_regression(df).items():
    print(f"{k:20s} average error {v['MAE']:.2f} min, R2 {v['R2']:.3f}")

head("New station sites (3 stations)")
km, sub = ml.cluster_incidents(df, 3)
cur = np.array([city.coords(s) for s in city.nodes_of_kind("station")])
xy = sub[["x_km", "y_km"]].values
print(km.cluster_centers_.round(2))
print(f"Average distance to nearest station: now {ml.avg_distance_to_nearest(xy, cur):.2f} km, "
      f"with new sites {ml.avg_distance_to_nearest(xy, km.cluster_centers_):.2f} km")
