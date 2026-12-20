"""Integer certificate for a graph with tied joint minima.

Run python -B degenerate/exact.py from the extracted verification directory
after charts/theorem.py and directions/single_source.py. Inputs are the
39 by 39 site-4 response forms expressed over common integer denominators.
Only the tested backgrounds and single-source Hessian coefficients are fitted.

An edge is represented by (k, H) and has capacity
   k ln(2)/8 + h (x tensor n)^T H (x tensor n) / den.
Here h >= 0, h ||x||^2 <= 1/8 and ||n||=1. This includes every direction
at once. The common sign of the quadratic correction to each star follows
from the exact positive semidefinite checks. No floating comparison is used.
"""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N = 39
ZERO = np.zeros((N, N), dtype=object)
EDGES = dict(bridge="01 12 02 23 34 45 35", square="01 12 23 03 34 45 25")
TESTS = dict(bridge="0 1 35 035 135", square="0 1 5 05 15 25 a 25a")
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def row_bound(A, den):
    assert A.shape == (N, N) and np.array_equal(A, A.T)
    return Q(int(np.max(np.abs(A).sum(axis=1))), den)


def psd_rank(A):
    """Integer Schur complements. Zero pivots require a vanishing row."""
    assert np.array_equal(A, A.T)
    # Compress out the zero rows before fraction-free elimination.
    idx = np.flatnonzero(np.any(A != 0, axis=1))
    B = A[np.ix_(idx, idx)].copy()
    last, rank = 1, 0
    while len(B):
        pivot = int(B[0, 0])
        assert pivot >= 0
        if not pivot:
            assert not any(B[0])
            B = B[1:, 1:]
            continue
        numer = pivot * B[1:, 1:] - B[1:, :1] @ B[:1, 1:]
        assert np.all(numer % last == 0)
        B = numer // last
        last, rank = pivot, rank + 1
    return rank


def data(graph, chart, terminal):
    d = chart["site4"]
    den = d["den"]
    assert den == chart["den"]
    raw = d["numerators"].copy()
    if graph == "square":
        assert terminal["den"] == den
        assert raw["C25"] == terminal["numerators"]["C25"]
        raw.update(terminal["numerators"])
    C = {u: np.array(raw["C"+u], dtype=object) for u in TESTS[graph].split()}
    for A in C.values():
        assert all(type(t) is int for t in A.flat)
        assert row_bound(A, den) < 3
    # Every control on the certified chart has norm below 1.023.
    params = chart["chart"]
    assert sum(Q(v)**2 for row in params["K"] for v in row) < 36
    assert 1+Q(params["r"])*(6+Q(params["c"])) < Q(1023, 1000)
    assert Q(1023, 1000)**2 / 10 < Q(1, 8)
    return C, den


def atoms(graph, C):
    # For the square only 25 is tested, never the extra atom 2 in isolation.
    if graph == "bridge":
        base = {"0": 2, "1": 2, "35": 3}
        pairs = [("0","35"), ("1","35")]
        coeff = {k: C[k] for k in base}
    else:
        base = {"0": 2, "1": 2, "5": 2, "2": 1, "a": 1}
        pairs = [("0","5"), ("1","5"), ("2","a")]
        coeff = {k: C[k] if k != "2" else C["25"]-C["5"] for k in base}
    defects = {}
    for i,j in pairs:
        a = "25" if (i,j) == ("2","a") else i
        defects[i,j] = C[a]+C[j]-C[a+j]
    return base, coeff, defects


def run(graph, chart, terminal):
    C, den = data(graph, chart, terminal)
    base, coeff, D = atoms(graph, C)
    central, sink = ["s"+i+j for i,j in D], "sink"
    internal = list(base) + central + [sink]
    degree = {a: sum(a in p for p in D) for a in base}
    # d = ln(2)/8 > 1/12 from the first term of 2 atanh(1/3).
    # All direct and all centre-to-sink capacities are strictly larger than d.
    assert min(8*base[a]-degree[a] for a in base) >= 7
    bounds = {a: row_bound(M, den) for a,M in coeff.items()}
    losses = {i+j: row_bound(M, den) for (i,j),M in D.items()}
    assert max(bounds.values()) < 3 and max(losses.values()) < Q(1, 2)
    assert Q(6,12) > Q(3,8) and Q(1,12) > Q(1,16)
    ranks = {i+j: psd_rank(M) for (i,j),M in D.items()}
    assert min(ranks.values()) > 0
    assert all(not np.any(M[:3]) for M in D.values())

    # The atomic graph is connected. Every physical output gets a dedicated
    # leaf of capacity ln(2), including the qubits never selected.
    links = [(a, sink, 8*base[a]-degree[a], coeff[a]) for a in base]
    for s,((i,j),M) in zip(central,D.items()):
        links.extend([(s,i,1,ZERO), (s,j,1,ZERO), (s,sink,2,-M)])
    physical = EDGES[graph].split()
    leaves = {}
    for v in "012345":
        for t in range(5-sum(v in e for e in physical)):
            label = "a" if graph == "square" and v=="3" and t==0 else v
            parents = [key for key in base if label in key]
            assert len(parents) <= 1
            leaves[v+str(t)] = (parents or [sink])[0]
    assert len(leaves)==16 and set(leaves.values()) == set(base) | {sink}
    # The table includes assignments that cut a terminal edge (also for a).
    # Store each cut as an integer offset in units of ln(2)/8 and a matrix.
    tables=[]
    for bits in product((False,True),repeat=len(internal)):
        side=dict(zip(internal,bits))
        k, H=0, ZERO.copy()
        for a,b,m,W in links:
            if side[a]!=side[b]:
                k+=m
                H+=W
        tables.append((k,H,tuple(side[p] for p in leaves.values())))
    singletons={}
    for j,name in enumerate(leaves):
        bg=min(k+8*sum(t!=(i==j) for i,t in enumerate(flags)) for k,_,flags in tables)
        assert bg==8
        singletons[name]=bg//8
        # A split leaf group costs at least ln 2 even at finite h. The only
        # possible singleton group is the explicitly tested port a.
        assert list(leaves.values()).count(leaves[name])>=2 or leaves[name]=="a"
    if graph=="square":
        assert not np.any(C["a"])
        assert np.array_equal(C["25"]-C["5"],-D["1","5"])
    assert all(psd_rank(-H)>=0 for H in coeff.values())
    report = {}
    for u,M in C.items():
        rank = psd_rank(-M)
        baseline = sum(len(set(e)&set(u)) == 1 for e in physical) + int("a" in u)
        assert baseline == sum(b for a,b in base.items() if set(a) <= set(u))
        assert baseline <= (5 if graph=="bridge" else 4)
        selected=tuple(leaf[0] in u or ("a" in u and leaf=="30") for leaf in leaves)
        winners=ties=terminal_cuts=0
        gap_units=[]
        for k,H,flags in tables:
            missing=sum(t!=s for t,s in zip(flags,selected))
            terminal_cuts+=int(missing>0)
            extra=k+8*(missing-baseline)
            assert extra>=0
            change=H-M
            if extra:
                if Q(extra,12)<=row_bound(change,den)/8:
                    psd_rank(change)
                gap_units.append(extra)
            else:
                ties+=1
                winners+=int(psd_rank(change)==0)
        assert winners==(2 if u=="a" else 1)
        assert ties=={"035":2,"135":2,"05":2,"15":2,"a":2,"25a":3}.get(u,1)
        assert terminal_cuts==2**len(internal)-2**len(D)
        report[u]=dict(bonds=baseline,negative_response_rank=rank,
                       assignments=len(tables),cut_leaf_cases=terminal_cuts,
                       tied_at_zero=ties,matrix_identities=winners,
                       min_positive_background_gap_in_d=min(gap_units))
    return dict(rows=report, atoms=base, centres=central,
                direct_bounds={a:str(b) for a,b in bounds.items()},
                centre_bounds={a:str(b) for a,b in losses.items()},
                defect_ranks=ranks, leaf_to_atom=leaves,single_qubit_bits=singletons,
                verified_assignments=sum(t["assignments"] for t in report.values()))


def main():
    chart = read("charts/certificate.json")
    terminal = read("directions/single_source.json")["terminal"]
    result = dict(domain="0 <= h ||x||^2 <= 1/8, h >= 0, ||n|| = 1",
                  d="ln(2)/8", terminal_weight="ln(2)",
                  bound_chart_norm="1023/1000", certified_chart_h="1/10")
    for g in EDGES:
        result[g] = run(g,chart[g],terminal)
        print(g, result[g]["verified_assignments"], "assignments checked")
    result["status"] = "PASS"
    (HERE/"exact.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

