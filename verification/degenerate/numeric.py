"""Dense single-source responses and two independent graph optimisations.

Run after the full numerical calculations in charts and directions. This test
reads dense physical Grams and numerical controls only. It uses neither the
rational certificate nor its graph construction code. Boundary leaves are
identified into a source and a sink in each max-flow calculation. In parallel,
the costs of all assignments of the interior sites are evaluated explicitly.
"""
from collections import deque
from itertools import product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 402342
LN2 = np.log(2.)
D = LN2 / 8
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def read(name):
    return json.loads((ROOT/name).read_bytes())


def dense(graph):
    tag = graph+"_C"
    with np.load(ROOT/"charts/dense/numerical_network.npz",allow_pickle=False) as z:
        C = {k[len(tag):]:z[k] for k in z if k.startswith(tag)}
    if graph == "square":
        with np.load(ROOT/"directions/port.npz",allow_pickle=False) as z:
            assert np.max(abs(C["25"]-z["25"])) < 1.e-12
            C["25a"], C["a"] = z["25a"], z["a"]
    return C


def probes(graph):
    # Three coordinate axes at e0 and at the independently fitted point.
    nominal = read("directions/numerical/axes.json")[graph]["nominal"]
    for x in (np.eye(13)[0], np.array(nominal["x"])):
        for axis in np.eye(3):
            yield x, axis
    if graph=="square":
        for case in read("directions/port_numeric.json")["blind_tests"]:
            yield np.array(case["x"]),np.array(case["axis"])
    # Include off-chart controls with negative entries.
    rng = np.random.default_rng(SEED)
    for _ in range(64):
        x = rng.normal(0,.12,13)
        x[0] += 1-x.sum()
        n = rng.normal(size=3)
        yield x,n/np.linalg.norm(n)


def plan(graph):
    # Nodes 0,1 share centre neighbours with 2, the last node is outside.
    # A leaf string gives the terminal names attached to the corresponding
    # interior vertex. Repeated characters are distinct physical outputs.
    if graph=="bridge":
        # Atomic groups 0,1,35, two centres, exterior
        N = 6
        leaves = ["000","111","33555","","","22444"]
        edges = [(0,5),(1,5),(2,5),(0,3),(2,3),(3,5),(1,4),(2,4),(4,5)]
        rows = {"0":2,"1":2,"35":3,"035":5,"135":5}
    else:
        # Atomic groups 0,1,5,2,a, three centres, exterior. b is traced.
        N = 9
        leaves = ["000","111","555","22","a","","","","b444"]
        edges = [(0,8),(1,8),(2,8),(3,8),(4,8),
                 (0,5),(2,5),(5,8),(1,6),(2,6),(6,8),(3,7),(4,7),(7,8)]
        rows = {"0":2,"1":2,"5":2,"05":4,"15":4,"25":3,"a":1,"25a":4}
    assert sum(map(len,leaves))==16 and N==len(leaves)
    assignments = np.array(list(product((0,1),repeat=N)))
    result = {}
    for u,bonds in rows.items():
        connections = edges+[(j,N+int(leg in u)) for j,legs in enumerate(leaves) for leg in legs]
        # Node N is the unselected terminal, N+1 the selected terminal.
        z = np.column_stack([assignments,np.zeros(len(assignments)),np.ones(len(assignments))])
        costs = np.stack([z[:,i]!=z[:,j] for i,j in connections],axis=1).astype(float)
        result[u] = (bonds*LN2,connections,costs)
    for j in range(16):
        edges1=edges+[(i,N+int(k==j)) for k,i in enumerate(i for i,L in enumerate(leaves) for _ in L)]
        table=np.stack([z[:,a]!=z[:,b] for a,b in edges1],axis=1).astype(float)
        result["p"+str(j)]=(LN2,edges1,table)
    return N,result


def capacities(graph,c,h):
    if graph=="bridge":
        vals = [2*LN2-D+h*c["0"], 2*LN2-D+h*c["1"], 3*LN2-2*D+h*c["35"],
                D,D,2*D-h*(c["0"]+c["35"]-c["035"]),
                D,D,2*D-h*(c["1"]+c["35"]-c["135"])]
    else:
        vals = [2*LN2-D+h*c["0"], 2*LN2-D+h*c["1"], 2*LN2-2*D+h*c["5"],
                LN2-D+h*(c["25"]-c["5"]), LN2-D+h*c["a"],
                D,D,2*D-h*(c["0"]+c["5"]-c["05"]),
                D,D,2*D-h*(c["1"]+c["5"]-c["15"]),
                D,D,2*D-h*(c["25"]+c["a"]-c["25a"])]
    return np.array(vals+[LN2]*16)


def maximum_flow(N, edges, weights):
    # Edmonds-Karp on a small undirected network with parallel edges.
    cap = np.zeros((N+2,N+2))
    for (i,j),w in zip(edges,weights):
        cap[i,j] += w
        cap[j,i] += w
    flow = 0.
    while True:
        previous = [-1]*(N+2)
        previous[N+1] = N+1
        queue = deque([N+1])
        while queue and previous[N] == -1:
            v = queue.popleft()
            for k,r in enumerate(cap[v]):
                if r>1.e-15 and previous[k]<0:
                    previous[k] = v
                    queue.append(k)
        if previous[N] == -1:
            return flow
        path = []
        j = N
        while j!=N+1:
            i = previous[j]
            path.append((i,j))
            j = i
        increment = min(cap[i,j] for i,j in path)
        flow += increment
        for i,j in path:
            cap[i,j] -= increment
            cap[j,i] += increment


def run(graph):
    A = dense(graph)
    N,test = plan(graph)
    out = {u:dict(max_flow_error=0.,max_enum_error=0.,max_slope_error=0.) for u in test}
    smallest = 1.e6
    for count,(x,n) in enumerate(probes(graph),1):
        assert abs(x.sum()-1)<1.e-12 and abs(n@n-1)<1.e-12
        v = np.kron(x,n)
        c = {k:float(v@M@v) for k,M in A.items()}
        for level in (0,1,2):
            h = level/(16*(x@x))
            weights = capacities(graph,c,h)
            smallest = min(smallest,float(min(weights)))
            assert smallest > 0.
            for u,(cost,edges,table) in test.items():
                assert len(edges)==len(weights)
                port=u.startswith("p")
                if port: c[u]=0.
                stats=out[u]
                flow = maximum_flow(N,edges,weights)
                values = table@weights
                minimum = float(min(values))
                target = cost+h*c[u]
                e1,e2 = abs(flow-target),abs(minimum-target)
                assert max(e1,e2)<1.e-13
                stats["max_flow_error"]=float(max(e1,stats["max_flow_error"]))
                stats["max_enum_error"]=float(max(e2,stats["max_enum_error"]))
                if port: continue
                if level==0:
                    ties = int(np.count_nonzero(abs(values-minimum)<1.e-13))
                    assert ties=={"035":2,"135":2,"05":2,"15":2,"a":2,"25a":3}.get(u,1)
                    stats["background_multiplicity"]=ties
                else:
                    slope_error = abs((flow-cost)/h-c[u])
                    stats["max_slope_error"] = float(max(stats["max_slope_error"],slope_error))
                    assert slope_error < 1.e-11
    singletons=[out.pop("p"+str(j)) for j in range(16)]
    return dict(singleton_max_error=max(max(a.values()) for a in singletons),
                singleton_checks=16*count*3,rows=out, probes=count, minimum_capacity=smallest, assignments_per_row=2**N,
                optimisations=len(out)*count*3,
                maximum_cost_error=max(max(a["max_flow_error"],a["max_enum_error"]) for a in out.values()),
                maximum_slope_error=max(a["max_slope_error"] for a in out.values()))


def main():
    report = dict(seed=SEED, h_times_norm_squared=[0,1/16,1/8])
    for graph in ("bridge","square"):
        r=report[graph]=run(graph)
        print(graph,r["optimisations"],"cuts",r["maximum_cost_error"],r["maximum_slope_error"])
    report["status"]="PASS"
    (HERE/"numeric.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

