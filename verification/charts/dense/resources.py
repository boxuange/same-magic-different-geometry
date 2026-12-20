"""Independent floating reconstruction of the eight Grams from physical encoders.

Each column is a normalised 22-qubit Choi tangent built by dense contraction.
No exact routines or archived Grams, amplitudes, erasure tables or masks.
Uses a Bell transform for the three magic coefficients. The five regional
losses are evaluated by matrix projection at each physical decoder.
"""
from pathlib import Path
import json

import numerical_network as net
import numpy as np

HERE = Path(__file__).resolve().parent
REGIONS = {"bridge": "12 02 34 35 235".split(), "square": "25 12 34 03 235".split()}
N = 2**11


def coefficient_matrix(decoded):
    # Global physical decode order from RouteDecoder is
    # m2 m3 m5 q0 q1 q2 q3 | m0 s0 b1 | m1 s1 b0 | m4 b2 b3 | R0 ... R5.
    # Pair each left bit with its partner. Keep 01 as an ordinary Bell pair.
    left = [0, 1, 2, 7, 10, 13, 3, 4, 5, 6, 8]
    right = [18, 19, 21, 16, 17, 20, 12, 9, 14, 15, 11]
    return decoded.reshape([2]*22).transpose(left+right).reshape(N, N)/8


def bell_transform(decoded):
    # For every bit-flip pattern x, take the Walsh transform of
    # the diagonal (j xor x, j). Each component is <X^x Z^z | psi>.
    amp = coefficient_matrix(decoded)
    j = np.arange(N)
    amp = amp[np.bitwise_xor.outer(j,j),j]
    for k in range(11):
        a = amp.reshape(-1,2,1<<k)
        v = a[:,0].copy()
        a[:,0] += a[:,1]
        a[:,1] = v-a[:,1]
    amp /= np.sqrt(N)
    return amp


def allowed_sector(x, z):
    """Admissible real quadratures of i Hermitian generators.

    A nonidentity Pauli on a logical pair fixes the matter block.
    If two matter blocks are occupied, no auxiliary label can be reached.
    If one is occupied, all cut operators must lie on the same side.
    The spectator pair belongs entirely to the fourth block. Any nontrivial
    spectator label admits both phases within that single block. With no
    occupied matter blocks, both auxiliary blocks can be used, supplying
    either phase for any non-vacuum label.
    """
    nz = x | z
    matter_blocks = int(bool(nz & 0b11100000000)) + int(bool(nz & 0b00011100000))
    if not matter_blocks:
        return {0, 1} if nz else {1}
    if matter_blocks == 2 and (nz & 31):
        return set()
    if nz & 1:
        return {0, 1}
    return {1 ^ ((x & z).bit_count() & 1)}


def magic(decoded):
    # Keep only components above the cutoff in the floating Bell transform.
    # The total discarded l2 norm is checked independently for each route.
    rows = {}
    missing = 0.
    for j, psi in enumerate(decoded):
        a = bell_transform(psi)
        nz = np.abs(a) > 1.e-14
        for x, z in zip(*np.nonzero(nz)):
            line = rows.setdefault((int(x),int(z)),np.zeros(13, complex))
            line[j] = a[x,z]
        a[nz] = 0
        missing = max(missing, float(np.linalg.norm(a)))
    net.require(missing < 1.e-11, "Bell transform truncation")
    full, total, local_removed, syndrome = [np.zeros((13,13)) for _ in range(4)]
    for (x,z),line in rows.items():
        allowed = allowed_sector(x,z)
        for k, part in enumerate((line.real,line.imag)):
            g = np.outer(part,part)
            full += g
            if x or z:
                total += g
            if (x|z) & 1:
                syndrome += g
            if k not in allowed:
                local_removed += g
    return full, dict(total=4*total, syndrome=4*syndrome, full_nl=4*local_removed), missing


def gram(rows):
    return (rows @ rows.conj().T).real


class Regional:
    """Project away single-factor tangents and regional unitary motion."""
    def __init__(self, edges, tensor, u, v):
        self.dm = 2**len(u)
        self.D, _ = net.patch(edges, tensor, u)
        self.d = len(self.D)
        self.dq = self.d//self.dm
        outside = [i for i in net.FULL if i not in u]
        shape = list(net.sizes(edges).values())+[2]*6
        order = [int(i) for i in u]+[6+int(i) for i in u]
        order += [int(i) for i in outside]+[6+int(i) for i in outside]
        self.view = lambda y: y.reshape(shape).transpose(order).reshape(self.d,self.dm,-1)
        self.baseline = self.view(v).reshape(self.d,-1).copy()
        self.mproj = np.empty((13, v.size//self.dm**2), complex)
        self.matter = np.empty((13, self.dm**2), complex)
        self.recovery = np.empty((13,self.d**2), complex)
        net.require(net.maximum(self.baseline @ self.baseline.T*(self.d/64)-np.eye(self.d)) <
                    1.e-12, "regional baseline")

    def append(self, j, a):
        dm, dq, d = self.dm, self.dq, self.d
        x = self.view(a)
        # Project the decoded M and its own reference on their Bell ray.
        # Use a short matrix product to avoid materialising the full decode.
        dec = self.D.reshape(dm,dq,d).transpose(1,2,0).reshape(dq,d*dm)
        mproj = dec @ x.reshape(d*dm,-1)
        self.mproj[j] = mproj.ravel()/(8*np.sqrt(dm))
        # L is the orthogonal projection coefficient of the tangent
        # onto operators acting on the region alone, with inner product Tr/d.
        ov = x.reshape(d,-1) @ self.baseline.T
        L = (self.D @ ov @ self.D.T)*(d/64)
        # Remove the traceless matter part. This is the second single-factor
        # tangent, already made orthogonal to the first one.
        lm = L.reshape(dm,dq,dm,dq).trace(axis1=1,axis2=3)/dq
        self.matter[j] = (lm-np.eye(dm)*np.trace(lm)/dm).ravel()/np.sqrt(dm)
        # Orthogonal interaction component of an anti-Hermitian generator.
        lq = L.reshape(dm,dq,dm,dq).trace(axis1=0,axis2=2)/dm
        interaction = L-np.kron(lm,np.eye(dq))-np.kron(np.eye(dm),lq)+np.eye(d)*np.trace(L)/d
        self.recovery[j] = (interaction-interaction.conj().T).ravel()/(2*np.sqrt(d))

    def loss(self, full):
        return full-gram(self.mproj)-gram(self.matter)-gram(self.recovery)


def run(graph):
    t,edges = net.tensor(),net.EDGES[graph]
    v,a,corr = net.build(edges,t,net.inputs(graph)[0])
    net.require(corr < 1.e-12, "tangent correction")
    route = net.RouteDecoder(edges,t)
    identity = coefficient_matrix(route.transform(v))
    net.require(net.maximum(identity-np.eye(N)/np.sqrt(N))<1.e-13, "global baseline pairing")
    del identity
    decoded = route.transform(a)
    del a
    full, mats, missing = magic(decoded[p] for p in route.perms)
    regions = {u:Regional(edges,t,u,v) for u in REGIONS[graph]}
    del v
    max_norm_error = 0.
    for j, p in enumerate(route.perms):
        physical = route.transform(decoded[p], True)
        max_norm_error = max(max_norm_error, abs(np.linalg.norm(physical)**2/64-full[j,j]))
        for r in regions.values():
            r.append(j, physical)
        print(graph, "regional resources", j+1, "/ 13", flush=True)
        del physical
    net.require(max_norm_error < 1.e-12,"two evaluations of Choi norm")
    for u,r in regions.items():
        mats["ci_"+u] = r.loss(full)
    for k,v in mats.items():
        net.require(net.maximum(v-v.T)<1.e-12 and np.linalg.eigvalsh(v)[0]>-1.e-11,k)
        mats[k] = .5*(v+v.T)
    np.savez_compressed(HERE/(graph+"_resources.npz"),**mats)
    return {"input_sha256":net.DIGEST[graph],"max_choinorm_sq_error":float(max_norm_error),
            "max_discarded_vector_norm":missing, "reference":{k:v[0,0] for k,v in mats.items()}}


if __name__=="__main__":
    report = {g:run(g) for g in REGIONS}
    report["status"] = "PASS"
    (HERE/"resources.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")

