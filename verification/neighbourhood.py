"""Exact six-row certificate for the square local-neighbourhood test.

Run after charts/theorem.py and directions/whole/check.py.  Here a weight
is allowed to depend on the entire retained neighbour set of site 4.  This
is a different hypothesis from seven edges responding to a remote source.

Use one common unit axis and define
    U = 2 C(5) - C(05) - C(25)
    V = C(03) - C(023)
    W = C(123) - C(03).
The six rows belong to the regular list.  Each contrast vanishes for
any assignment C(S_4), including the vertex-local reference.  The checks
below certify max(U,V,W) > 10^(-7) ||y||^2 everywhere on the punctured
square chart.  This implies a Euclidean residual > 10^(-7) ||y||^2/sqrt(6).
All arithmetic entering the inequalities is rational.
"""
from pathlib import Path
import json
import sympy as sp

if not __debug__:
    raise RuntimeError("Run Python without -O")

ROOT = Path(__file__).resolve().parent
Q = sp.Rational
I3 = sp.eye(3)
ROWS = ["5", "05", "25", "03", "023", "123"]
CONTRASTS = sp.Matrix([[2, -1, -1, 0, 0, 0],
                       [0, 0, 0, 1, -1, 0],
                       [0, 0, 0, -1, 0, 1]])


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf8"))


def minors(M):
    """Positive definite by Sylvester's criterion."""
    assert M == M.T
    vals = [M[:i, :i].det() for i in range(1, M.rows + 1)]
    assert min(vals) > 0
    return list(map(str, vals))


def matrix(a):
    return sp.Matrix(a).applyfunc(Q)


def block_list(H, indices):
    """No interference terms between distinct routes in these contrasts."""
    blocks = {i: H[3*i:3*i+3, 3*i:3*i+3] for i in indices}
    assert sp.diag(*(blocks.get(i, sp.zeros(3)) for i in range(13))) == H
    for B in blocks.values():
        for sign in (-1, 1):
            minors(Q(".07")*I3 + sign*B)
    return blocks


def chart_bounds(g):
    """Check the chart contraction and a sharper bound on routes 5 and 6."""
    cert = g["chart"]
    free = cert["F"]
    pivot = cert["P"]
    assert free == [1, 2, 11, 12]
    assert pivot == sorted(set(range(13)) - set(free))
    E = sp.eye(13)[:, pivot]
    G = [sp.Matrix(A)/g["den"] for A in g["grams"].values()]
    assert len(G) == 8 and all(A == A.T for A in G)
    J = sp.Matrix([list(2*A[:, 0]) for A in G] + [[1]*13])
    R = (J*E).inv()
    K = sp.eye(13)[:, free] - E*R*J[:, free]
    assert K == matrix(cert["K"])
    A = [sum((R[i, j]*M for j, M in enumerate(G)), sp.zeros(13)) for i in range(9)]
    r, c = Q(cert["r"]), Q(cert["c"])
    assert (r, c) == (Q(".0009"), Q("1.6"))

    def norms(terms, a, b, d):
        # K^T A_i K, K^T A_i E and E^T A_i E stacked over i.
        for L, P, lim in ((K, K, a), (K, E, b), (E, E, d)):
            assert sum(z*z for M in terms for z in (L.T*M*P)) < lim*lim
        return r*(a + 2*b*c + d*c*c)

    assert norms(A, 659, 203, 174) < c and 2*r*(203 + 174*c) < 1
    rho = norms([A[pivot.index(i)] for i in (5, 6)], 109, 38, 31)
    assert rho == Q(".278964") < Q(".28")
    return K, rho


def run():
    g = load("charts/certificate.json")["square"]
    full = load("directions/whole/check.json")
    assert full["status"] == "PASS" and g["den"] == full["raw_den"]
    edges = full["edges"]
    labels = []
    for u in ROWS:
        assert "4" not in u and u in full["orders"]
        # Every exterior hub has at most one retained neighbour.
        for i in "23":
            if i not in u:
                assert sum(i in e and e.replace(i, "") in u for e in edges) <= 1
        labels.append("".join(j for j in "35" if j in u))
    assert labels == ["5"]*3 + ["3"]*3
    design = sp.Matrix([[int(z == b) for b in ("5", "3")] for z in labels])
    assert CONTRASTS*design == sp.zeros(3, 2)
    assert max(sum(c*c for c in row) for row in CONTRASTS.tolist()) == 6
    C = [sp.Matrix(full["rows_raw"][u])/full["raw_den"] for u in ROWS]
    for group in (C[:3], C[3:]):
        assert all(H[:3, :3] == group[0][:3, :3] for H in group)
    U, V, W = [sum((c*H for c, H in zip(row, C)), sp.zeros(39))
               for row in CONTRASTS.tolist()]
    K, rho = chart_bounds(g)
    T = matrix(g["local"]["4"]["C"])
    assert T.det() != 0
    A, B = [P.T*P for P in (T[1:, :], T[:2, :])]
    assert U == sp.diag(sp.zeros(3), A, B, sp.zeros(24), A, B)
    minors(A + B - Q(".0034")*I3)
    for P in (T[1:, :], T[:2, :]):
        minors(P*P.T - Q(".0234")*sp.eye(2))
    v = block_list(V, [9, 10])
    w = block_list(W, [5, 6, 9, 10])
    result = {"rows": ROWS, "source": 4, "neighbours": labels,
              "contrasts": [list(map(int, t)) for t in CONTRASTS.tolist()],
              "radius": "0.0009", "routes_56_error_factor": str(rho),
              "axis_tests": {}, "route_block_norm_upper": "0.07"}
    for j, letter in enumerate(("X", "Z")):
        n = T.inv()[:, 2*j]
        assert (A, B)[j]*n == sp.zeros(3, 1)
        L = K[[5, 6], [j, j+2]]
        small = minors(L.T*L - Q(".37")**2*sp.eye(2))
        large = minors(Q("1.24")**2*sp.eye(2) - L.T*L)
        values = lambda d: {i: (n.T*M*n)[0]/n.dot(n) for i, M in d.items()}
        vv, ww = values(v), values(w)
        assert min(vv.values()) > Q(".0006")
        assert min(ww[5], ww[6]) > Q(".0099")
        result["axis_tests"][letter] = {
            "axis_unnormalised": list(map(str, n)),
            "V_diagonal": {str(i): str(x) for i, x in vv.items()},
            "W_diagonal": {str(i): str(x) for i, x in ww.items()},
            "singular_lower_037_minors": small,
            "singular_upper_124_minors": large}

    # Divide route amplitudes by ||y|| and responses by ||y||^2.
    # If U <= delta, the smaller of the two free pair norms is < .006.
    delta = Q("1e-7")
    low, high, dist = Q(".006"), Q(".999"), Q(".003")
    assert delta < Q(".0034")*low**2 and 1-low**2 > high**2
    # The axis is near the null line of the dominant pair. The squared
    # distance to the nearer signed unit vector is at most twice sin^2.
    assert 2*delta < high**2 * Q(".0234") * dist**2
    assert Q(".37")*high - Q("1.24")*low - Q(".28") > Q(".08")
    # Unit-vector quadratic forms vary by <= 2 ||block|| times distance.
    drift = 2 * Q(".07") * dist
    assert Q(".0006") - drift >= Q(".00018")
    assert Q(".0099") - drift >= Q(".009")
    # V <= delta now bounds the squared norm of routes 9,10. The 5,6
    # pair has norm > .08 and therefore forces W above delta.
    lower = Q(".009")*Q(".08")**2 - Q(".07")*delta/Q(".00018")
    assert lower > delta
    result.update(delta=str(delta), W_lower_if_U_and_V_small=str(lower), status="PASS")
    return result


if __name__ == "__main__":
    cert = run()
    (ROOT / "neighbourhood.json").write_text(json.dumps(cert, indent=2)+"\n", encoding="utf8")
    print("PASS. Square six-row neighbourhood test, uniform coefficient > 1e-7.")
