"""Route finding on the city graph.

Every algorithm returns a SearchResult so they can be compared fairly:
path, cost (minutes), nodes expanded, max frontier size, runtime (ms).
"""
import heapq
import time
from collections import deque
from dataclasses import dataclass, field

from city import heuristic


@dataclass
class SearchResult:
    algorithm: str
    path: list = field(default_factory=list)
    cost: float = float("inf")
    expanded: int = 0
    max_frontier: int = 0
    runtime_ms: float = 0.0
    found: bool = False
    explored_order: list = field(default_factory=list)


def _path_cost(graph, path):
    total = 0
    for a, b in zip(path, path[1:]):
        total += next(w for n, w in graph[a] if n == b)
    return total


def _finish(graph, name, path, expanded, frontier_peak, t0, order):
    ms = (time.perf_counter() - t0) * 1000
    if path is None:
        return SearchResult(name, [], float("inf"), expanded, frontier_peak, ms, False, order)
    return SearchResult(name, path, _path_cost(graph, path), expanded, frontier_peak, ms, True, order)


def _rebuild(parent, goal):
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    return path[::-1]


# ---------------- BFS / DFS ----------------
def bfs(graph, start, goal):
    t0 = time.perf_counter()
    frontier = deque([start])
    parent = {start: None}
    expanded, peak, order = 0, 1, []
    while frontier:
        peak = max(peak, len(frontier))
        node = frontier.popleft()
        expanded += 1
        order.append(node)
        if node == goal:
            return _finish(graph, "BFS", _rebuild(parent, goal), expanded, peak, t0, order)
        for nb, _ in graph[node]:
            if nb not in parent:
                parent[nb] = node
                frontier.append(nb)
    return _finish(graph, "BFS", None, expanded, peak, t0, order)


def dfs(graph, start, goal):
    t0 = time.perf_counter()
    frontier = [(start, None)]  # stack of (node, who pushed it)
    parent = {}
    visited = set()
    expanded, peak, order = 0, 1, []
    while frontier:
        peak = max(peak, len(frontier))
        node, par = frontier.pop()
        if node in visited:
            continue
        visited.add(node)
        parent[node] = par
        expanded += 1
        order.append(node)
        if node == goal:
            return _finish(graph, "DFS", _rebuild(parent, goal), expanded, peak, t0, order)
        for nb, _ in reversed(graph[node]):
            if nb not in visited:
                frontier.append((nb, node))
    return _finish(graph, "DFS", None, expanded, peak, t0, order)


# ---------------- UCS / DLS / IDDFS ----------------
def ucs(graph, start, goal):
    t0 = time.perf_counter()
    frontier = [(0, start)]
    best = {start: 0}
    parent = {start: None}
    done = set()
    expanded, peak, order = 0, 1, []
    while frontier:
        peak = max(peak, len(frontier))
        g, node = heapq.heappop(frontier)
        if node in done:
            continue
        done.add(node)
        expanded += 1
        order.append(node)
        if node == goal:
            return _finish(graph, "UCS", _rebuild(parent, goal), expanded, peak, t0, order)
        for nb, w in graph[node]:
            ng = g + w
            if ng < best.get(nb, float("inf")):
                best[nb] = ng
                parent[nb] = node
                heapq.heappush(frontier, (ng, nb))
    return _finish(graph, "UCS", None, expanded, peak, t0, order)


def _dls_recursive(graph, node, goal, limit, path, counter, order):
    counter[0] += 1
    order.append(node)
    if node == goal:
        return list(path)
    if limit == 0:
        return "cutoff"
    cutoff = False
    for nb, _ in graph[node]:
        if nb in path:  # avoid cycles along the current path
            continue
        path.append(nb)
        res = _dls_recursive(graph, nb, goal, limit - 1, path, counter, order)
        path.pop()
        if res == "cutoff":
            cutoff = True
        elif res is not None:
            return res
    return "cutoff" if cutoff else None


def dls(graph, start, goal, limit=5):
    t0 = time.perf_counter()
    counter, order = [0], []
    res = _dls_recursive(graph, start, goal, limit, [start], counter, order)
    path = res if isinstance(res, list) else None
    return _finish(graph, f"DLS (limit={limit})", path, counter[0], limit + 1, t0, order)


def iddfs(graph, start, goal, max_depth=30):
    t0 = time.perf_counter()
    total_expanded, order = 0, []
    for depth in range(max_depth + 1):
        counter, o = [0], []
        res = _dls_recursive(graph, start, goal, depth, [start], counter, o)
        total_expanded += counter[0]
        order = o
        if isinstance(res, list):
            r = _finish(graph, f"IDDFS (depth={depth})", res, total_expanded, depth + 1, t0, order)
            return r
        if res is None:  # whole space exhausted, no solution
            break
    return _finish(graph, "IDDFS", None, total_expanded, 0, t0, order)


# ---------------- Greedy / A* ----------------
def greedy(graph, start, goal):
    t0 = time.perf_counter()
    frontier = [(heuristic(start, goal), start)]
    parent = {start: None}
    seen = {start}
    expanded, peak, order = 0, 1, []
    while frontier:
        peak = max(peak, len(frontier))
        _, node = heapq.heappop(frontier)
        expanded += 1
        order.append(node)
        if node == goal:
            return _finish(graph, "Greedy Best-First", _rebuild(parent, goal), expanded, peak, t0, order)
        for nb, _ in graph[node]:
            if nb not in seen:
                seen.add(nb)
                parent[nb] = node
                heapq.heappush(frontier, (heuristic(nb, goal), nb))
    return _finish(graph, "Greedy Best-First", None, expanded, peak, t0, order)


def astar(graph, start, goal):
    t0 = time.perf_counter()
    frontier = [(heuristic(start, goal), 0, start)]
    best = {start: 0}
    parent = {start: None}
    done = set()
    expanded, peak, order = 0, 1, []
    while frontier:
        peak = max(peak, len(frontier))
        _, g, node = heapq.heappop(frontier)
        if node in done:
            continue
        done.add(node)
        expanded += 1
        order.append(node)
        if node == goal:
            return _finish(graph, "A*", _rebuild(parent, goal), expanded, peak, t0, order)
        for nb, w in graph[node]:
            ng = g + w
            if ng < best.get(nb, float("inf")):
                best[nb] = ng
                parent[nb] = node
                heapq.heappush(frontier, (ng + heuristic(nb, goal), ng, nb))
    return _finish(graph, "A*", None, expanded, peak, t0, order)


ALGORITHMS = {
    "BFS": bfs,
    "DFS": dfs,
    "UCS": ucs,
    "DLS": dls,
    "IDDFS": iddfs,
    "Greedy": greedy,
    "A*": astar,
}


def compare_all(graph, start, goal, dls_limit=5):
    results = []
    for name, fn in ALGORITHMS.items():
        results.append(fn(graph, start, goal, dls_limit) if name == "DLS" else fn(graph, start, goal))
    return results
