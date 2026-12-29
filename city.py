"""The city: places, roads and travel times as a weighted graph.

The city is a weighted graph. Nodes are places (hospitals, ambulance stations,
neighbourhoods). Edges carry travel time in minutes. Each node has (x, y)
coordinates in km, used by the A* / Greedy heuristic.
"""
import math

# name -> (x_km, y_km, kind)
NODES = {
    "Central Hospital":   (5.0, 5.0, "hospital"),
    "North Clinic":       (5.5, 9.0, "hospital"),
    "East Medical":       (10.0, 5.5, "hospital"),
    "Station A":          (2.0, 3.0, "station"),
    "Station B":          (8.0, 8.0, "station"),
    "Station C":          (8.5, 2.0, "station"),
    "Old Town":           (1.5, 6.5, "area"),
    "Market":             (4.0, 7.0, "area"),
    "University":         (7.0, 6.5, "area"),
    "Riverside":          (6.5, 3.0, "area"),
    "Industrial Zone":    (10.5, 2.5, "area"),
    "Suburb West":        (0.5, 2.0, "area"),
    "Suburb North":       (3.0, 10.0, "area"),
    "Highway Junction":   (7.5, 5.0, "area"),
    "Lakeside":           (9.5, 9.5, "area"),
}

# (a, b, travel_minutes) - undirected
EDGES = [
    ("Station A", "Suburb West", 4),
    ("Station A", "Old Town", 7),
    ("Station A", "Central Hospital", 6),
    ("Station A", "Riverside", 9),
    ("Old Town", "Market", 5),
    ("Old Town", "Suburb North", 9),
    ("Market", "Central Hospital", 4),
    ("Market", "North Clinic", 5),
    ("Market", "University", 6),
    ("Suburb North", "North Clinic", 5),
    ("Central Hospital", "Riverside", 5),
    ("Central Hospital", "University", 5),
    ("Central Hospital", "Highway Junction", 4),
    ("North Clinic", "Station B", 7),
    ("University", "Station B", 4),
    ("University", "Highway Junction", 3),
    ("Highway Junction", "East Medical", 4),
    ("Highway Junction", "Riverside", 4),
    ("Riverside", "Station C", 4),
    ("Station C", "Industrial Zone", 4),
    ("Industrial Zone", "East Medical", 6),
    ("East Medical", "Lakeside", 6),
    ("Station B", "Lakeside", 4),
]


def build_graph():
    """Return adjacency dict: node -> list of (neighbour, minutes)."""
    graph = {n: [] for n in NODES}
    for a, b, w in EDGES:
        graph[a].append((b, w))
        graph[b].append((a, w))
    return graph


BUSY = {"Central Hospital", "Market", "University", "Highway Junction"}     # the centre jams first


def with_traffic(graph, traffic):
    """The same roads with slower travel times. Traffic is 0 (free) to 1 (jammed)."""
    return {a: [(b, w * (1 + traffic * (0.9 if a in BUSY or b in BUSY else 0.4))) for b, w in roads]
            for a, roads in graph.items()}


def coords(node):
    x, y, _ = NODES[node]
    return (x, y)  # tuple


def euclid_km(a, b):
    (x1, y1), (x2, y2) = coords(a), coords(b)
    return math.hypot(x1 - x2, y1 - y2)


def heuristic(a, b, speed_kmh=60.0):
    """Admissible heuristic: straight-line distance at max speed, in minutes.

    The fastest edge in this map is ~1.2 km/min at best, so 60 km/h
    (1 km/min) never overestimates the true travel time.
    """
    return euclid_km(a, b) / speed_kmh * 60.0


def nodes_of_kind(kind):
    return [n for n, (_, _, k) in NODES.items() if k == kind]
