"""Exact graph checks for the disconnected-patch witness (Python + SymPy).

Run from any directory. The only output file is geometry.json beside this file.
All graph weights here are geometric. Logical/reference legs carry no capacity.
The change-of-graph argument is analytic. Its edge identity is checked on all
endpoint patterns and illustrated on all connected five-node graphs with edge
weights in {absent, 1, 2} and three designated terminals.

No tensor, physical Gram or resource certificate is used. All derived residuals
refer to the site-4 diagonal source coefficient and the specified row sets.
"""

from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path

import sympy as sp


if not __debug__:
    raise RuntimeError("Use Python without -O to enable exact checks.")

OUT = Path(__file__).resolve().with_name("geometry.json")
VERTICES = "012345"
EDGES = {
    "bridge": "01 12 02 23 34 45 35".split(),
    "square": "01 12 23 03 34 45 25".split(),
}
PATCHES = {
    "bridge": "0 1 4 5 12 02 34 35 235 035 135".split(),
    "square": "0 5 25 12 34 235 4 1 15 03".split(),
}


def cut(edges, side):
    return [int((u in side) != (v in side)) for u, v in edges]


def corners(side):
    return [int(i not in side and set(t) - {i} <= set(side))
            for t in ("012", "345") for i in t]


def peel(edges, side):
    """Earlier same-side vertices and same-side physical terminals are fixed."""
    left = set(side)
    all_unprocessed = set(VERTICES)
    order = []
    while left:
        possible = [i for i in sorted(left)
                    if sum(i in e and set(e) <= all_unprocessed for e in edges) <= 2]
        assert possible, (edges, side)
        i = possible[0]
        order.append(i)
        all_unprocessed.remove(i)
        left.remove(i)
    return "".join(order)


def chambers(graph):
    """All 2^6 choices of tensor vertices for each fixed set of physical leaves."""
    edges = EDGES[graph]
    leaves = {i: 5 - sum(i in e for e in edges) for i in VERTICES}
    assert sum(leaves.values()) == 16
    sides = ["".join(i for i in VERTICES if mask & (1 << int(i))) for mask in range(64)]
    rows = {}
    for u in PATCHES[graph]:
        left, right = peel(edges, u), peel(edges, set(VERTICES) - set(u))
        order = left + right
        assert sorted(order) == list(VERTICES)

        def capacity(side):
            return sum(cut(edges, side)) + sum(leaves[i] for i in set(side) ^ set(u))

        base = capacity(u)
        costs = []
        for x in sides:
            cost = capacity(x)
            costs.append(cost)
            assert cost >= base + len(set(x) ^ set(u))
            # Replay the local majority correction for this particular competitor.
            y = set(x)
            for i in order:
                if (i in y) != (i in u):
                    before = capacity(y)
                    y ^= {i}
                    assert before - capacity(y) >= 1
            assert y == set(u)
        assert [sides[k] for k, cost in enumerate(costs) if cost == min(costs)] == [u]
        gap = sorted(costs)[1] - base
        assert gap == 1
        rows[u] = {
            "peel_patch": left, "peel_complement": right,
            "minimum": base, "second_best_gap": gap, "unit_costs_by_mask": costs,
        }
    return {
        "physical_leaf_count": leaves,
        "mask": "entry k retains tensor vertex i iff bit i of k is 1",
        "weighted_gap_per_misplaced_vertex": "at least w0-5*eta for |w_e-w0|<=eta<w0/5",
        "patches": rows,
    }


def vector(labels, coeffs):
    assert set(coeffs) <= set(labels)
    return [coeffs.get(u, 0) for u in labels]


def serial(matrix):
    return [[int(v) if v.is_Integer else str(v) for v in row] for row in matrix.tolist()]


def design(graph, labels, include_corners=False):
    """Check a full left-null basis, reference fit and exact residual polynomial."""
    assert all("4" not in s for s in labels)
    edges = EDGES[graph]
    names = list(edges)
    if include_corners:
        assert graph == "bridge"
        names += [t + "@" + i for t in ("012", "345") for i in t]
    m = sp.Matrix([cut(edges, s) + (corners(s) if include_corners else []) for s in labels])
    A, B, C = sp.symbols("A B C")
    ref = {frozenset(): 0, frozenset("3"): A, frozenset("5"): B, frozenset("35"): C}
    rhs = sp.Matrix([ref[frozenset("35").intersection(u)] for u in labels])
    h, d0, d1, d = sp.symbols("h D0 D1 D")
    if graph == "bridge":
        weights = [0, 0, 0, 0, C-B, B, 0] + ([0]*6 if include_corners else [])
        checks = {"D0": vector(labels, {"0": 1, "35": 1, "035": -1}),
                  "D1": vector(labels, {"1": 1, "35": 1, "135": -1})}
        s, t = d0+d1, d0-d1
        expected = s**2/8 + t**2/4
        target = sp.Matrix([d0, d1])
        if not include_corners and "12" in labels:
            checks["h"] = vector(labels, {"0": 1, "1": -1, "12": -1, "02": 1})
            target = sp.Matrix([d0, d1, h])
            expected = s**2/8 + (t**2-t*h+h**2)/3
        combined = sp.Matrix(checks["D0"]) + sp.Matrix(checks["D1"])
        assert combined.dot(combined) == 8
        lower = "(D0+D1)^2/8"
    else:
        t = (A+B-C)/2
        weights = ([t, -t, 0, -t, A-t, B+t, -t] if "03" in labels
                   else [0, 0, 0, 0, C-B, B, 0])
        checks = {"D": vector(labels, {"1": 1, "5": 1, "15": -1})}
        target = sp.Matrix([d])
        expected = d**2/3
        lower = "D^2/3"
    l = sp.Matrix(list(checks.values()))
    assert l*m == sp.zeros(l.rows, m.cols)
    assert l.rank() == l.rows == m.rows - m.rank()
    assert (m*sp.Matrix(weights) - rhs).applyfunc(sp.expand) == sp.zeros(m.rows, 1)
    gram_inv = (l*l.T).inv()
    # Orthogonal projector onto ker(M^T); c^T projector c = ||c-Mw_opt||^2.
    projector = l.T * gram_inv * l
    assert projector**2 == projector and projector*m == sp.zeros(m.rows, m.cols)
    assert sp.expand((target.T*gram_inv*target)[0] - expected) == 0
    return {
        "rows": labels, "columns": names, "matrix": serial(m), "rank": m.rank(),
        "left_null_basis_as_rows": checks, "basis_order_for_inverse": list(checks),
        "inverse_row_gram": serial(gram_inv),
        "residual_squared": str(expected), "residual_squared_lower_bound": lower,
        "reference_site4_response": [str(v) for v in rhs],
        "reference_weights": [str(v) for v in weights],
    }


def graph_independent():
    """Check the cut uncrossing identity per edge and test an exhaustive finite class."""
    # Each endpoint has two membership bits, first for X and second for Y.
    for a, b in product(range(4), repeat=2):
        lhs = int((a & 1) != (b & 1)) + int((a & 2) != (b & 2))
        rhs = int((a != 0) != (b != 0)) + int((a == 3) != (b == 3))
        rhs += 2 * int({a, b} == {1, 2})
        assert lhs == rhs
    # Terminals 0,1,2 are A, B and the complement. Nodes 3 and 4 are free.
    # Grouping physical terminals of each class into a single vertex and adding
    # parallel capacities gives the same terminal cut problem.
    pairs = list(combinations(range(5), 2))
    choices = [[mask | (j << 3) for j in range(4)] for mask in (1, 2, 3)]
    incidence = {m: [k for k, (i, j) in enumerate(pairs) if ((m >> i) ^ (m >> j)) & 1]
                 for m in range(1, 31)}
    connected = saturated = regular = 0
    for weights in product(range(3), repeat=len(pairs)):
        # Every nontrivial cut must cost more than zero. Only half are distinct.
        if any(not any(weights[k] for k in incidence[m]) for m in range(1, 16)):
            continue
        connected += 1
        cost = {m: sum(weights[k] for k in incidence[m]) for c in choices for m in c}
        f = [min(cost[m] for m in c) for c in choices]
        if f[0]+f[1] != f[2]:
            continue
        saturated += 1
        xs, ys, zs = [[m for m in c if cost[m] == f[i]] for i, c in enumerate(choices)]
        for x, y in product(xs, ys):
            assert x & y == 0 and (x | y) in zs
            assert not any(weights[k] for k in set(incidence[x]) & set(incidence[y]))
            assert all(not w or ((k in incidence[x]) + (k in incidence[y]) ==
                                 int(k in incidence[x | y])) for k, w in enumerate(weights))
        if len(zs) == 1:
            regular += 1
            assert len(xs) == len(ys) == 1
    assert connected > saturated > regular > 0

    # Star on A,B,C with one free centre. At t=0 the two AB cuts tie.
    # With t=epsilon^2 delta^2, a defect t has source Hessian coefficient 2.
    examples = []
    for t in (Fraction(0), Fraction(1, 10000)):
        a, b, c = Fraction(1), Fraction(1), 2-t
        fa, fb, fab = min(a, b+c), min(b, a+c), min(a+b, c)
        assert fa+fb-fab == t and (a+b == c) == (t == 0)
        examples.append({"t": str(t), "A": str(fa), "B": str(fb),
                         "AB": str(fab), "gap": str(fa+fb-fab)})
    return {
        "edge_membership_patterns_checked": 16,
        "finite_test": "labelled five-node graphs, terminals A,B,C, two internal vertices",
        "graphs_checked": 3**len(pairs), "connected": connected,
        "saturating_AB": saturated, "saturating_AB_unique_joint_cut": regular,
        "degenerate_star_weights": ["1", "1", "2-t"], "star_examples": examples,
        "scope": "The finite test illustrates the general edge-by-edge proof. The latter requires "
                 "baseline additivity and a regular joint minimum, connected fixed topology, "
                 "and continuous strictly positive capacities.",
    }


def main():
    results = {
        "scope": "Pure geometric capacities. No bulk entropy cost. Unit baseline capacity.",
        "reference_variables": "A=f({3}), B=f({5}), C=f({3,5}) for the site-4 source.",
        "chambers": {g: chambers(g) for g in EDGES},
        "designs": {}, "general_graph": graph_independent(),
    }
    b = [u for u in PATCHES["bridge"] if "4" not in u]
    s = [u for u in PATCHES["square"] if "4" not in u]
    for name, graph, rows, extra in (
            ("bridge", "bridge", b, False),
            ("bridge_plus_corners", "bridge", b, True),
            ("bridge_without_12_02", "bridge", [u for u in b if u not in ("12", "02")], False),
            ("square", "square", [u for u in s if u != "03"], False),
            ("square_plus_03", "square", s, False)):
        v = design(graph, rows, extra)
        results["designs"][name] = v
        print(name, "rows =", rows, "rank =", v["rank"], "squared residual =", v["residual_squared"])
    print("64 cuts per patch checked by enumeration and majority peeling.")
    print(results["general_graph"])
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print("PASS", OUT.name)


if __name__ == "__main__":
    main()
