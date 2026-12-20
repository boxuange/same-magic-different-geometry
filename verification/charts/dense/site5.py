"""Independent dense test with the logical source on 5 in the square.
Use a different physical grouping from the site-4 test. No erasure identities.
"""
from pathlib import Path
import numerical_network as net
import numpy as np

OUT = Path(__file__).resolve().parent

def source_rows(v, dims, u):
    # All logical qubits except 5 are included in the traced column.
    order = [int(i) for i in u] + [int(i) for i in net.FULL if i not in u]
    d = int(np.prod([dims[int(i)] for i in u]))
    return v.reshape(dims+[32,2]).transpose([7]+order+[6]).reshape(2*d,-1)

def run():
    graph = "square"
    h, _ = net.inputs(graph)
    t, edges = net.tensor(), net.EDGES[graph]
    v, a, _ = net.build(edges, t, h)
    route = net.RouteDecoder(edges, t)
    dims = list(net.sizes(edges).values())
    plan = {"04":("04","0","4"), "14":("14","1")}
    dec = {u:net.patch(edges,t,u)[0] for group in plan.values() for u in group}
    bases = {u:source_rows(v,dims,u) for u in plan}
    for y in bases.values():
        net.require(net.maximum((len(y)/64)*(y@y.T) - np.eye(len(y)))<net.TOL, "baseline")
    features = {u:[] for u in dec}
    decoded = route.transform(a)
    del a, v
    maxmatter = 0.
    pauli = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    for perm in route.perms:
        b = route.transform(decoded[perm], True)
        for parent,group in plan.items():
            d = len(dec[parent])
            gram = source_rows(b,dims,parent)@bases[parent].T
            x = np.einsum("aij,ikjl->akl",pauli,gram.reshape(2,d,2,d))/64
            x += x.conj().transpose(0,2,1)
            for u in group:
                r = net.partial(x,parent,u,dims) if parent!=u else x
                y = dec[u]@r@dec[u].T
                dm = 2**len(u)
                dq = len(dec[u])//dm
                matter = y.reshape(3,dm,dq,dm,dq).trace(axis1=2,axis2=4)
                maxmatter = max(maxmatter,net.maximum(matter))
                features[u].append((y.reshape(3,-1), matter.reshape(3,-1)))
    net.require(maxmatter < net.TOL, "matter source")
    result = {}
    for u,z in features.items():
        x,m = [np.vstack(c) for c in zip(*z)]
        result["C"+u] = -len(dec[u])*(x@x.conj().T).real + 2**len(u)*(m@m.conj().T).real
    for i in "01":
        result["D"+i+"_4"] = result["C"+i]+result["C4"]-result["C"+i+"4"]
    result["Dsum"] = result["D0_4"]+result["D1_4"]
    np.savez_compressed(OUT/"site5.npz", **{"square_"+k:g for k,g in result.items()})
    print("PASS, square source 5, maximum matter response",maxmatter,flush=True)

if __name__=="__main__":
    run()
