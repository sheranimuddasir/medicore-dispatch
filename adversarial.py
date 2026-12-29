"""Surge planning: choose resources that hold up against the worst case.

Scenario: ER surge planning as a two-player game.
  MAX = hospital director, chooses which ward to allocate the last free
        resource bundle to (bed + doctor).
  MIN = "nature" / worst-case surge, chooses which department receives the
        next critical patient wave.
Leaf value = expected patients saved (higher is better for the hospital).

A generic Minimax/Alpha-Beta is used on a game tree, and the same functions
also solve Tic-Tac-Toe as the classic validation of the algorithm.
"""
import time

# ---------- generic tree (nested lists / numbers) ----------

def minimax(node, maximizing, counter):
    counter[0] += 1
    if not isinstance(node, list):
        return node
    vals = [minimax(c, not maximizing, counter) for c in node]
    return max(vals) if maximizing else min(vals)


def alphabeta(node, maximizing, alpha, beta, counter):
    counter[0] += 1
    if not isinstance(node, list):
        return node
    if maximizing:
        best = float("-inf")
        for c in node:
            best = max(best, alphabeta(c, False, alpha, beta, counter))
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return best
    best = float("inf")
    for c in node:
        best = min(best, alphabeta(c, True, alpha, beta, counter))
        beta = min(beta, best)
        if beta <= alpha:
            break
    return best


def compare_on_tree(tree):
    c1, c2 = [0], [0]
    t0 = time.perf_counter()
    v1 = minimax(tree, True, c1)
    t1 = time.perf_counter()
    v2 = alphabeta(tree, True, float("-inf"), float("inf"), c2)
    t2 = time.perf_counter()
    return {
        "minimax_value": v1, "minimax_nodes": c1[0], "minimax_ms": (t1 - t0) * 1000,
        "alphabeta_value": v2, "alphabeta_nodes": c2[0], "alphabeta_ms": (t2 - t1) * 1000,
    }


# ER surge tree: MAX picks allocation (ICU-heavy / Trauma-heavy / Balanced),
# MIN picks surge type (Cardiac / Road accident / Flu), MAX picks follow-up
# staffing (2 options), leaf = patients saved out of 100.
ER_SURGE_TREE = [
    [  # ICU-heavy
        [62, 70],   # cardiac surge
        [40, 45],   # road-accident surge
        [55, 58],   # flu surge
    ],
    [  # Trauma-heavy
        [48, 52],
        [75, 80],
        [50, 53],
    ],
    [  # Balanced
        [60, 64],
        [58, 63],
        [59, 66],
    ],
]
ER_LABELS = {
    "max1": ["ICU-heavy", "Trauma-heavy", "Balanced"],
    "min": ["Cardiac surge", "Road-accident surge", "Flu surge"],
    "max2": ["Extra nurses", "Extra doctor"],
}


def best_allocation(tree=ER_SURGE_TREE):
    """Return (best root index, minimax value, per-option values)."""
    per_option = []
    for sub in tree:
        c = [0]
        per_option.append(alphabeta(sub, False, float("-inf"), float("inf"), c))
    best = max(range(len(per_option)), key=lambda i: per_option[i])
    return best, per_option[best], per_option


# ---------- Tic-Tac-Toe validation ----------
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for i, j, k in LINES:
        if b[i] != " " and b[i] == b[j] == b[k]:
            return b[i]
    return None


def ttt_value(board, player, use_ab, counter, alpha=float("-inf"), beta=float("inf")):
    counter[0] += 1
    w = winner(board)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if " " not in board:
        return 0
    maximizing = player == "X"
    best = float("-inf") if maximizing else float("inf")
    for i in range(9):
        if board[i] != " ":
            continue
        board[i] = player
        v = ttt_value(board, "O" if maximizing else "X", use_ab, counter, alpha, beta)
        board[i] = " "
        if maximizing:
            best = max(best, v)
            alpha = max(alpha, best)
        else:
            best = min(best, v)
            beta = min(beta, best)
        if use_ab and beta <= alpha:
            break
    return best


def ttt_best_move(board, player="X", use_ab=True):
    counter = [0]
    best_move, best_val = None, None
    maximizing = player == "X"
    for i in range(9):
        if board[i] != " ":
            continue
        board[i] = player
        v = ttt_value(board, "O" if maximizing else "X", use_ab, counter)
        board[i] = " "
        if best_val is None or (maximizing and v > best_val) or (not maximizing and v < best_val):
            best_val, best_move = v, i
    return best_move, best_val, counter[0]
