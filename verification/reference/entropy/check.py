"""Finite polar-encoder check. No model weights or reference Hessians are inputs."""
from pathlib import Path
import sys
import hashlib
import io
import json
import platform
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "charts" / "dense"))
import numerical_network as net
import finite_entropy as fe
import numpy as np


EPS = (2.e-3, 1.e-3, 5.e-4)
STEPS = (0.5, 0.25)
AXES = {"Z": (0., 0., 1.), "n": (1/3, 2/3, 2/3), "m": (2/3, 1/3, -2/3)}
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I = np.eye(2)
SIG = {k: np.einsum("a,aij->ij", x, PAULI) for k, x in AXES.items()}


def load_h(graph):
    # Only read the frozen Hamiltonians, never any witness, fit or control files.
    member = {"bridge": "S50/bridge_weighted_H_binary64.npy",
              "square": "S56/s55_frozen_binary64_weighted_H.npy"}[graph]
    with zipfile.ZipFile(net.ARCHIVE) as z:
        h = np.load(io.BytesIO(z.read(net.PREFIX + member)), allow_pickle=False)
    net.require(hashlib.sha256(h.astype("<c16").tobytes()).hexdigest()
                == net.DIGEST[graph], "Hamiltonian mismatch")
    return h


def decode_blocks(y, dims, u, decoder, sources):
    """Reduced states for every matrix unit on the source legs, in one Gram."""
    d, ns = len(decoder), 2**len(sources)
    assert not set(map(str, sources)).intersection(u)
    # Row = source ket label a, regional boundary label i.
    # Column = environment boundary label, unsourced logical label.
    order = ([6+j for j in sources] + [int(j) for j in u]
             + [j for j in range(6) if str(j) not in u]
             + [6+j for j in range(6) if j not in sources])
    rows = y.reshape(dims+[2]*6).transpose(order).reshape(ns*d, -1)
    gram = (rows @ rows.conj().T / 64).reshape(ns, d, ns, d)

    def state(op):
        r = np.einsum("ab,aibj->ij", op, gram)
        return decoder @ r @ decoder.conj().T

    return state


def keep_cut(a, u, edges, edge):
    """Diagnostic: keep M_U and just one cut qubit after ordinary decoding."""
    cuts = [e for e in edges if len(set(e).intersection(u)) == 1]
    axis = cuts.index(edge) + 1
    m = 2**len(u)
    shape = [m] + [2]*len(cuts)
    order = [0, axis] + [k for k in range(1, len(shape)) if k != axis]
    a = a.reshape(shape*2).transpose(order + [k+len(shape) for k in order])
    env = 2**(len(cuts)-1)
    return a.reshape(2*m, env, 2*m, env).trace(axis1=1, axis2=3)


def hessian_terms(blocks):
    """Two terms of the von Neumann entropy Hessian at finite encoder epsilon."""
    r, x, y, z = blocks
    p, u = np.linalg.eigh((r + r.conj().T)/2)
    net.require(p[0] > 0., "entropy Hessian requires full rank")
    x, y, z = (u.conj().T @ b @ u for b in (x, y, z))
    diff = p[:, None]-p[None, :]
    kernel = np.broadcast_to(1/p, diff.shape).copy()
    np.divide(np.log1p(diff/p), diff, out=kernel, where=diff != 0.)
    # Center log by a scalar for stability; Tr Z = 0 for the physical family.
    return np.array([-np.vdot(x, kernel*y).real, -np.dot(z.diagonal().real, np.log(p*len(p)))])


def measure(blocks, u, mixed, stats):
    m = 2**len(u)
    r, x, y, z = blocks
    q = len(r)//m
    matter = [b.reshape(m, q, m, q).trace(axis1=1, axis2=3) for b in blocks]
    bilinear, product = hessian_terms(blocks)-hessian_terms(matter)
    stats["max_source_trace"] = max(stats["max_source_trace"],
                                     *[float(abs(b.trace())) for b in blocks[1:]])

    def entropy(a):
        return fe.proto_offset(a, u, stats)

    def diff(h):
        if mixed:
            return sum(i*j*entropy(r + i*h*x + j*h*y + (i*j*h*h)*z)
                       for i in [-1, 1] for j in [-1, 1])/(4*h*h)
        return (entropy(r+h*x)+entropy(r-h*x)-2*entropy(r))/(h*h)

    coarse, fine = map(diff, STEPS)
    return np.array([bilinear + product, bilinear, product,
                     (4*fine-coarse)/3, coarse, fine])


def samples(y, graph, dec, stats, baseline=False):
    edges = net.EDGES[graph]
    dims = list(net.sizes(edges).values())
    out = {}

    def record(key, blocks, u, mixed=False):
        if baseline:
            d = len(blocks[0])
            stats["baseline_scaled_error"] = max(
                stats["baseline_scaled_error"], net.maximum(d*blocks[0]-np.eye(d)),
                *(net.maximum(d*x) for x in blocks[1:]))
            return
        out[key] = measure(blocks, u, mixed, stats)

    def single(site, regions):
        for u in regions:
            state = decode_blocks(y, dims, u, dec[u], (site,))
            r = state(I)
            for axis in ("Z", "n"):
                x = state(SIG[axis])
                blocks = r, x, x, np.zeros_like(x)
                key = f"{axis}{site}/{u}"
                record(key, blocks, u)
                aux = "35" if graph == "bridge" else "235"
                if site == 4 and u == aux:
                    for e in ("34", "45"):
                        b = [keep_cut(a, u, edges, e) for a in blocks]
                        record(key+"|"+e, b, u)

    if graph == "bridge":
        single(0, ("1", "12", "235"))
        single(4, ("5", "35", "235"))
    else:
        single(4, ("5", "25", "03", "235"))
    # Mixed tests include both degree-three sources, and also pairs for which
    # both diagonal curvatures are nonzero. Retain the product-input derivative.
    pairs = [("5", 2, 3), ("1", 2, 3), ("12", 0, 3)]
    if graph == "square":
        pairs.append(("03", 1, 4))
    for u, i, j in pairs:
        state = decode_blocks(y, dims, u, dec[u], (i, j))
        r, x, y1, z = [state(np.kron(a, b)) for a, b in
                       [(I, I), (SIG["n"], I), (I, SIG["m"]), (SIG["n"], SIG["m"])]]
        key = f"n{i}m{j}/{u}"
        record(key, (r, x, y1, z), u, True)
        record(key+".ii", (r, x, x, np.zeros_like(x)), u)
        record(key+".jj", (r, y1, y1, np.zeros_like(y1)), u)
    if baseline:
        return
    for axis in ("Z", "n"):
        a, b = axis+"0/", axis+"4/"
        if graph == "bridge":
            out[a+"corner"] = out[a+"12"]-out[a+"1"]-out[a+"235"]
            out[b+"nested"] = out[b+"35"]-out[b+"235"]
            aux = b+"35"
        else:
            out[b+"defect"] = out[b+"235"]-out[b+"5"]-out[b+"03"]
            out[b+"nested"] = out[b+"5"]-out[b+"25"]
            out[b+"check34"] = out[b+"235|34"]-out[b+"03"]
            aux = b+"235"
        out[b+"check45"] = out[aux+"|45"]-out[b+"5"]
        out[b+"aux_corner"] = out[aux]-out[aux+"|45"]-out[aux+"|34"]
    return out


def run(graph):
    edges = net.EDGES[graph]
    t = net.tensor()
    v, a, tangent_err = net.build(edges, t, load_h(graph))
    reg = ("1", "12", "235", "5", "35") if graph == "bridge" else ("1", "12", "235", "5", "25", "03")
    dec = {u: net.patch(edges, t, u)[0] for u in reg}
    stats = dict(trace_error=0., hermiticity_error=0., min_d_times_eigenvalue=1.,
                 max_source_trace=0., polar_error=0., tangent_correction=tangent_err,
                 baseline_scaled_error=0.)
    samples(v, graph, dec, stats, baseline=True)
    net.require(stats["baseline_scaled_error"] < 1e-11, graph+" undeformed state")
    raw = {}
    for eps in EPS:
        pair = []
        for e in (eps, -eps):
            print(f"{graph} epsilon={e:+.5f}", flush=True)
            y, err = fe.polar(v, a, e)
            stats["polar_error"] = max(stats["polar_error"], err)
            pair.append(samples(y, graph, dec, stats))
            del y
        for k, val in pair[0].items():
            raw.setdefault(k, []).append((val+pair[1][k])/(2*eps**2))
    results = {}
    for k, vals in raw.items():
        lo, hi = [(4*y-x)/3 for x, y in zip(vals[:-1], vals[1:])]
        results[k] = dict(even_scaled=[v.tolist() for v in vals],
                          richardson_coarse=lo.tolist(), richardson_fine=hi.tolist())
        if any(q in k for q in ["corner", "defect", "nested", "check", "m"]):
            print(f"  {k:18s} H={hi[0]:+.12g} FD={hi[3]:+.12g} dH={hi[0]-lo[0]:+.3g}", flush=True)
    stats["max_H_vs_FD"] = max(abs(v["richardson_fine"][0]-v["richardson_fine"][3])
                               for v in results.values())
    stats["max_H_change"] = max(abs(v["richardson_fine"][0]-v["richardson_coarse"][0])
                                for v in results.values())
    mixed = [v["richardson_fine"] for k, v in results.items() if "m" in k and "." not in k]
    stats["max_abs_mixed_H"] = max(abs(v[0]) for v in mixed)
    stats["max_abs_mixed_FD"] = max(abs(v[3]) for v in mixed)
    print(stats, flush=True)
    return dict(stats=stats, results=results)


def main():
    data = dict(python=platform.python_version(), numpy=np.__version__,
                h_sha256=net.DIGEST, axes=AXES, control=[1]+[0]*12, eps=EPS,
                source_steps=STEPS, units="nats",
                columns=["H", "H_bilinear", "H_product", "entropy_FD", "FD_coarse", "FD_fine"])
    for graph in ("bridge", "square"):
        data[graph] = run(graph)
    for graph in ("bridge", "square"):
        stats, results = data[graph]["stats"], data[graph]["results"]
        net.require(max(stats[k] for k in ("trace_error", "hermiticity_error",
                                           "max_source_trace", "polar_error")) < 1e-10, graph)
        net.require(max(stats["max_H_vs_FD"], stats["max_H_change"]) < 1e-9, graph+" convergence")
        for k, rec in results.items():
            h, _, _, fd, *_ = rec["richardson_fine"]
            if ("m" in k and "." not in k) or "nested" in k or "check" in k:
                net.require(max(abs(h), abs(fd)) < 1e-9, graph+" "+k)
            if "corner" in k or "defect" in k:
                net.require(max(h, fd) < -1e-6, graph+" "+k)
            if k.startswith(("n0m3/12.", "n1m4/03.")):
                net.require(max(h, fd) < -1e-6, graph+" active paired diagonals "+k)
        checks = ([("n0/12", "n0m3/12.ii")] if graph == "bridge" else
                  [(axis+"4/defect", axis+"4/aux_corner") for axis in ("Z", "n")])
        for left, right in checks:
            gap, aux = (results[k]["richardson_fine"] for k in (left, right))
            net.require(max(abs(gap[i]-aux[i]) for i in (0, 3)) < 1e-9, graph+" marginal check")
    data["status"] = "PASS"
    (HERE / "check.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("PASS")


if __name__ == "__main__":
    main()
