"""Direct, independent six-tensor floating point test for the disconnected witness.

Requires Python 3.10+, NumPy and opt_einsum. Uses only the original frozen
input archive. No project modules, source-selection identities, Pauli filtering
rules, resource constraints or Bell-partner formulas enter the response code.

Run: python -B dense/numerical_network.py
Output: numerical_network.{json,npz} next to this file.
NPZ convention: {graph}_C{region} is a real symmetric 39 x 39 matrix in
route-major order (route 0..12, source X,Y,Z). Its quadratic form on x ⊗ n
is the external single-site source Hessian C44, in nats, at order epsilon².
Additional keys are named in the JSON. No output is an exact certificate.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"

import hashlib
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import opt_einsum as oe


OUT = Path(__file__).resolve().parent
ARCHIVE = OUT / "inputs.zip"
PREFIX = "Majic_Minimal_Public_Proof_S39_S50_S56_S59/"
EDGES = {"bridge": ("01", "12", "02", "23", "34", "45", "35"),
         "square": ("01", "12", "23", "03", "34", "45", "25")}
DIGEST = {"bridge": "a3e7a046c69ef67d40a061d93509193f33acfec5e99f0d10eccd6a5841476e42",
          "square": "aa04469f3b4ed724d7f1af44036aa04f48224e99c33860bcc1d94e7968ded690"}
ROUTES = (None, (0,3), (3,0), (0,1), (1,0), (1,2), (2,1),
          (2,3), (3,2), (0,2), (2,0), (1,3), (3,1))
FULL = "012345"
TOL = 1.e-11


def require(cond, name):
    if not cond:
        raise ValueError(name)


def maximum(x):
    return float(np.max(np.abs(x)))


def inputs(graph):
    from centres import CENTRES
    name = {"bridge": "S50/bridge_weighted_H_binary64.npy",
            "square": "S56/s55_frozen_binary64_weighted_H.npy"}[graph]
    with zipfile.ZipFile(ARCHIVE) as z:
        h = np.load(io.BytesIO(z.read(PREFIX+name)), allow_pickle=False)
    require(hashlib.sha256(h.astype("<c16").tobytes()).hexdigest() == DIGEST[graph], "input hash")
    require(maximum(h-h.conj().transpose(0,2,1)) == 0, "non-Hermitian input")
    den, coeff = CENTRES[graph]
    return h, np.array(coeff,dtype=float)/den


def tensor():
    # Generate |0_L> by summing the 16 products of the four stabilisers on
    # |00000>. Each X flips the corresponding bit and each Z gives its phase.
    zero = np.zeros(32)
    for subset in range(16):
        index, sign = 0, 1
        for bit, gen in enumerate(("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")):
            if subset & (1 << bit):
                mask_x = int("".join("1" if c == "X" else "0" for c in gen), 2)
                mask_z = int("".join("1" if c == "Z" else "0" for c in gen), 2)
                sign *= (-1)**((index & mask_z).bit_count())
                index ^= mask_x
        zero[index] += sign
    t = np.column_stack((zero, zero[::-1]))
    require(maximum(t.T@t - 16*np.eye(2)) == 0, "local tensor")
    return t


def sizes(edges):
    return {v: 2**(5-sum(v in e for e in edges)) for v in FULL}


def contract(edges, tensors, region=FULL):
    # Raw (4 V_5) contractions. Labels 0..6 are internal bonds, 7..12
    # logical legs, 13.. open physical legs ordered by vertex and port.
    args, boundary, logical = [], [], []
    for v in region:
        bonds = [i for i, e in enumerate(edges) if v in e]
        ext = list(range(13+len(boundary), 13+len(boundary)+5-len(bonds)))
        boundary.extend(ext)
        logical.append(7+int(v))
        args.extend((tensors[int(v)].reshape([2]*6), bonds+ext+logical[-1:]))
    cut = [i for i,e in enumerate(edges) if len(set(e)&set(region)) == 1]
    return oe.contract(*args, boundary+logical+cut, optimize="greedy").reshape(2**len(boundary), -1)


def patch(edges, t, region):
    p = contract(edges, [t]*6, region)
    gram = p.T @ p
    scale = gram[0,0]
    err = maximum(gram/scale - np.eye(len(gram)))
    require(err < TOL, f"{region} patch isometry: {err}")
    return p.T/np.sqrt(scale), err


def build(edges, t, h):
    v = contract(edges, [t]*6).copy()
    gram = v.T@v
    require(maximum(gram-131072*np.eye(64)) == 0, "raw six-tensor Gram")
    scale = np.sqrt(gram[0,0])
    v /= scale
    a = np.zeros(v.shape, complex)
    for k in range(6):
        sites = [t]*6
        sites[k] = 1j*h[k]@t
        a += contract(edges, sites)
    a /= scale
    ov = v.T@a
    correction = (ov+ov.conj().T)/2
    a -= v@correction
    return v, a, maximum(correction)


class RouteDecoder:
    """Apply actual unitary patch decoders on 235,0,1,4 in physical order."""
    def __init__(self, edges, t):
        self.unitaries = [patch(edges, t, u)[0] for u in ("235", "0", "1", "4")]
        self.order = [2,3,5,0,1,4,6]
        self.dims = [sizes(edges)[v] for v in FULL]+[64]
        self.shape = [128,8,8,8,64]
        # The two 01 bond halves can be left prepared. All gates are identities
        # on both halves, so basis changes on this subsystem cancel.
        cut_pairs = ((3,4,5,6), (12,9,14,15))
        self.perms = []
        for route in ROUTES:
            perm = np.arange(65536)
            if route is not None:
                for axes in cut_pairs:
                    c, r = (15-axes[k] for k in route)
                    perm ^= ((perm >> c) & 1) << r
            self.perms.append(perm)

    def transform(self, a, reverse=False):
        if not reverse:
            a = a.reshape(self.dims).transpose(self.order)
        a = a.reshape(self.shape)
        for axis, op in enumerate(self.unitaries):
            new = np.tensordot(op.T if reverse else op, a, axes=(1,axis))
            a = np.moveaxis(new, 0, axis)
        if reverse:
            a = a.reshape([self.dims[i] for i in self.order]).transpose(np.argsort(self.order))
        return np.ascontiguousarray(a.reshape(65536,64))


def boundary_rows(encoder, dims, region):
    order = [int(v) for v in region] + [int(v) for v in FULL if v not in region]
    # Logical index remains untouched, second-to-last qubit is site 4.
    d = int(np.prod([dims[int(v)] for v in region]))
    return encoder.reshape(dims+[64]).transpose(order+[6]).reshape(d, -1, 2, 2)


def partial(op, region, keep, dims):
    # Trace physical boundary sites, before any regional change of basis.
    shape = [dims[int(v)] for v in region]
    op = op.reshape([3]+shape+shape)
    n = len(region)
    for i in reversed(range(n)):
        if region[i] not in keep:
            op = op.trace(axis1=i+1, axis2=i+n+1)
            n -= 1
    d = int(np.prod([dims[int(v)] for v in keep]))
    return op.reshape(3, d, d)


class PhysicalTrace:
    """Contract A P_4 V_0^dagger directly in the raw boundary computational basis."""
    def __init__(self, graph, t, v):
        edges = EDGES[graph]
        self.dims = list(sizes(edges).values())
        # Compute all desired smaller states by ordinary exterior partial traces.
        self.plan = ({"035":["035","0","35"], "135":["135","1"], "235":["235"]}
                     if graph == "bridge" else {"15":["15","1","5"], "05":["05","0"], "25":["25"]})
        self.dec, self.environment, self.features, self.stats = {}, {}, {}, {}
        for large, group in self.plan.items():
            y = boundary_rows(v, self.dims, large)
            d = y.shape[0]
            cols = y.transpose(2,0,1,3).reshape(2*d,-1).copy()
            # All four logical source matrix units, prior to perturbation.
            base = (cols@cols.T/64).reshape(2,d,2,d)
            for a in range(2):
                for b in range(2):
                    err = maximum(2*d*base[a,:,b,:] - (a==b)*np.eye(d))
                    require(err < TOL, "baseline or source independence")
            self.environment[large] = cols.T.copy()
            for u in group:
                D, p_err = patch(edges, t, u)
                other = "".join(vv for vv in FULL if vv not in u)
                _, comp_err = patch(edges, t, other)
                self.dec[u] = D
                self.features[u] = []
                self.stats[u] = {"patch_resid":p_err,"complement_resid":comp_err,
                                 "parent_region":large,"matter_source_norm_max":0.,
                                 "traceless_resid":0., "parent_logical_4_decoupling_resid":
                                 maximum(2*d*base.reshape(2*d,2*d)-np.eye(2*d))}

    def append(self, a):
        for large, group in self.plan.items():
            y = boundary_rows(a, self.dims, large)
            d = y.shape[0]
            y = y.transpose(2,0,1,3).reshape(2*d,-1)
            cross = y.reshape(2*d,-1) @ self.environment[large]
            cross = cross.reshape(2,d,2,d)/64
            blocks = np.stack([cross[0,:,1,:]+cross[1,:,0,:],
                               1j*(cross[1,:,0,:]-cross[0,:,1,:]),
                               cross[0,:,0,:]-cross[1,:,1,:]])
            blocks += blocks.conj().transpose(0,2,1)
            for u in group:
                r = blocks if u == large else partial(blocks, large, u, self.dims)
                D = self.dec[u]
                x = D @ r @ D.T
                dm = 2**len(u)
                dq = len(D)//dm
                matter = x.reshape(3,dm,dq,dm,dq).trace(axis1=2,axis2=4)
                stats = self.stats[u]
                stats["matter_source_norm_max"] = max(stats["matter_source_norm_max"],
                    float(np.max(np.linalg.norm(matter, axis=(1,2)))))
                stats["traceless_resid"] = max(stats["traceless_resid"],maximum(x.trace(axis1=1,axis2=2)))
                self.features[u].append((x.reshape(3,-1), matter.reshape(3,-1)))

    def grams(self):
        out = {}
        for u, parts in self.features.items():
            x, m = (np.vstack(vv) for vv in zip(*parts))
            # For a single affine source the Hessian needs only the first
            # density derivative. Keep the matter subtraction unconditionally.
            out[u] = -len(self.dec[u])*(x @ x.conj().T).real + 2**len(u)*(m @ m.conj().T).real
            require(self.stats[u]["matter_source_norm_max"] < TOL, f"matter: {u}")
            require(self.stats[u]["traceless_resid"] < TOL, f"trace: {u}")
        return out


def run(graph, output):
    print("Starting", graph, flush=True)
    t = tensor()
    edges = EDGES[graph]
    h, centre = inputs(graph)
    v, ref, corr = build(edges, t, h)
    route = RouteDecoder(edges, t)
    decoded = route.transform(v)
    fixed = max(maximum(decoded[p]-decoded) for p in route.perms)
    inverse = maximum(route.transform(decoded, True)-v)
    del decoded
    require(max(fixed, inverse, corr) < TOL, "unitary or tangent issue")
    physical = PhysicalTrace(graph, t, v)
    decoded = route.transform(ref)
    residual = 0.
    for j, p in enumerate(route.perms):
        a = route.transform(decoded[p], True)
        if j == 0:
            require(maximum(a-ref)<TOL, "tangent decoder inverse")
            del ref
        ov = v.T@a
        residual = max(residual, maximum(ov + ov.conj().T))
        physical.append(a)
        del a
        print(f"  {graph} {j+1}/13", flush=True)
    require(residual < TOL, "Stiefel residual")
    grams = physical.grams()
    output.update({graph+"_C"+u: g for u,g in grams.items()})
    defects = {}
    if graph == "bridge":
        old = grams["35"]-grams["235"]
        for vtx in "01":
            defects[vtx+"_35"] = grams[vtx]+grams["35"]-grams[vtx+"35"]
    else:
        old = grams["5"]-grams["25"]
        defects["1_5"] = grams["1"]+grams["5"]-grams["15"]
        defects["0_5"] = grams["0"]+grams["5"]-grams["05"]
    total = sum(defects.values())
    output.update({graph+"_D"+name:g for name,g in defects.items()})
    output[graph+"_W"] = old
    output[graph+"_Dsum"] = total
    nested = total if graph == "bridge" else defects["1_5"]
    delta = nested - old
    check = {"max_all_39x39":maximum(delta),
             "max_Z_13x13":maximum(delta[2::3,2::3]),
             "reference_bloch_max_abs":maximum(total[:3,:3])}
    require(max(check.values()) < TOL, f"Gram mismatch {check}")
    centre_map = np.kron(centre.reshape(-1,1), np.eye(3))
    summary = {}
    for name, g in dict(**defects, Dsum=total, W=old).items():
        bloch = centre_map.T @ g @ centre_map
        summary[name] = {"reference_Z":float(g[2,2]),"centre_Z":float(bloch[2,2]),
                         "centre_bloch_matrix":bloch.tolist(),
                         "centre_bloch_eigenvalues":np.linalg.eigvalsh(bloch).tolist(),
                         "minimum_39x39_eigenvalue":float(np.linalg.eigvalsh(g)[0])}
    require(summary["Dsum"]["centre_bloch_eigenvalues"][0] > 0., "centre positivity")
    print(graph, check, flush=True)
    return {"H_sha256":DIGEST[graph], "numerical_centre":centre.tolist(),
            "orthogonality_checks":{"V0_fixed":fixed, "decoder_inverse":inverse,
                                    "Stiefel_correction":corr, "Stiefel_max_abs":residual},
            "patch_checks":physical.stats, "identity_residuals":check, "witnesses":summary}


def main():
    start = time.perf_counter()
    matrices = {}
    report = {"scope":"Direct full six-tensor, floating point. No resource-root or analytic proof.",
              "python":platform.python_version(), "numpy":np.__version__, "opt_einsum":oe.__version__,
              "npz_order":"route 0..12 then X,Y,Z", "routes":ROUTES, "tolerance":TOL}
    for graph in EDGES:
        report[graph] = run(graph, matrices)
    report["npz_keys"] = sorted(matrices)
    report["status"] = "PASS"
    report["seconds"] = round(time.perf_counter()-start, 2)
    np.savez_compressed(OUT/"numerical_network.npz", **matrices)
    (OUT/"numerical_network.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print("PASS", report["seconds"], "s")


if __name__ == "__main__":
    main()
