"""Exact Choi calculations in a sparse Bell basis, from the two raw H arrays.
No archived Gram matrix or envelope is an input to the reconstruction. All
products involving H use
arbitrary-precision integers. Signed tensor permutations use small int64s.
"""
from pathlib import Path
from functools import reduce, lru_cache
from itertools import product
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions.")
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "inputs.zip"
PREFIX = "Majic_Minimal_Public_Proof_S39_S50_S56_S59/"
ROUTES = [None,(0,3),(3,0),(0,1),(1,0),(1,2),(2,1),(2,3),(3,2),(0,2),(2,0),(1,3),(3,1)]
SPECS = {
    "bridge": ("01 12 02 23 34 45 35", "12 02 34 35 235",
               "S50/bridge_weighted_H_binary64.npy",
               "a3e7a046c69ef67d40a061d93509193f33acfec5e99f0d10eccd6a5841476e42"),
    "square": ("01 12 23 03 34 45 25", "25 12 34 03 235",
               "S56/s55_frozen_binary64_weighted_H.npy",
               "aa04469f3b4ed724d7f1af44036aa04f48224e99c33860bcc1d94e7968ded690")
}
# Pauli digit d = x + 2*z represents the REAL matrix X^x Z^z.
I = np.eye(2,dtype=np.int64)
X = I[::-1]
Z = np.diag(np.array([1,-1],dtype=np.int64))
P = (I, X, Z, X@Z)
def word(s):
    return reduce(np.kron, (P[d] for d in s))
def perfect():
    h = np.eye(32,dtype=np.int64)[:,0]
    for w in ("XZZXI","IXZZX","XIXZZ","ZXIXZ"):
        h = h + word(tuple("IXZ".index(a) for a in w))@h
    return np.stack([h,h[::-1]],axis=1)
T = perfect()
D3 = list(product(range(4),repeat=3))
B3 = [word(s) for s in D3]
lookup = {(sg*b).tobytes():(s,sg) for s,b in zip(D3,B3) for sg in [1,-1]}
def blocks(t, order):
    return t.reshape((2,)*6).transpose(order).reshape(8,8)
@lru_cache(None)
def dictionary(order, backwards):
    A = blocks(T, order)
    assert np.array_equal(A.T@A,4*np.eye(8,dtype=int))
    if backwards:
        A = A.T
    table = {}
    for s,p in zip(D3,B3):
        y = A@p@A.T
        assert not np.any(y % 4)
        table[s] = lookup[(y//4).tobytes()]
    return table

def circuit(edges, vertices, global_side=False):
    # Reverse peeling constructs a circuit of three-to-three Clifford gates.
    patch = set(vertices)
    boundary = [e for e in edges if len(set(e)&set("235"))==1]
    left, peeled, gates = patch.copy(), set(), []
    while left:
        for v in sorted(left):
            bonds = [e for e in edges if v in e]
            incoming = [e for e in bonds if not (set(e)&peeled)]
            if len(incoming) == 2:
                break
        else:
            raise ValueError("Peeling failed")
        def wire(e):
            if not global_side:
                return "e"+e
            if e=="01":
                return "s"+v
            if e in boundary:
                return ("q" if v in "235" else "b")+str(boundary.index(e))
            return "e"+e
        inp = [wire(e) for e in incoming]+["m"+v]
        out = [wire(e) for e in bonds if e not in incoming]+["p"+v+str(k) for k in range(5-len(bonds))]
        cols = [bonds.index(e) for e in incoming]+[5]
        order = tuple([k for k in range(5) if k not in cols]+cols)
        gates.append((int(v),inp,out,order))
        left.remove(v)
        peeled.add(v)
    return gates[::-1]

def propagate(state, gates, backwards=False):
    s = state.copy()
    phase = 1
    for _,inputs,outputs,order in (reversed(gates) if backwards else gates):
        src,dst = (outputs,inputs) if backwards else (inputs,outputs)
        p = tuple(s.pop(w,0) for w in src)
        out,sg = dictionary(order,backwards)[p]
        phase *= sg
        for w,d in zip(dst,out):
            if d:
                assert w not in s
                s[w] = d
    return s,phase

M = ["m"+str(i) for i in range(6)]
Q = ["q"+str(i) for i in range(4)]
QB = ["b"+str(i) for i in range(4)]
CAN = M+Q+["s0"]
def fold(s):
    # (A tensor B) Phi = (A B^T tensor I) Phi on a Bell ket.
    assert set(s) <= set(CAN+QB+["s1"])
    label = [s.get(k,0) for k in M]
    phase = 1
    for a,b in zip(Q+["s0"],QB+["s1"]):
        p,q = s.get(a,0), s.get(b,0)
        phase *= (-1)**(int(q==3)+int(bool((p&2) and (q&1))))
        label.append(p^q)
    return tuple(label),phase

def paired(s,gate):
    # CNOT conjugation preserves the all-X-before-all-Z convention.
    if gate is None:
        return s
    out = s.copy()
    for wires in (Q,QB):
        c,t = [wires[i] for i in gate]
        out[c] = s.get(c,0) ^ (s.get(t,0)&2)
        out[t] = s.get(t,0) ^ (s.get(c,0)&1)
    return out

def build_amplitudes(h,gates):
    den = max(float(x).as_integer_ratio()[1] for x in h.view(np.float64).flat)
    def scale(a):
        return np.vectorize(lambda x:int(x.as_integer_ratio()[0])*(den//x.as_integer_ratio()[1]),otypes=[object])(a)
    # dT = i H T. With W=T_rearranged/2, expand W^T dW in real Paulis.
    parts = (-scale(h.imag)@T,scale(h.real)@T)
    amps = defaultdict(lambda:np.zeros((2,13),dtype=object))
    for gi,(v,inp,_,order) in enumerate(gates):
        pre = [blocks(T,order).T@blocks(x[v],order) for x in parts]
        for digits,b in zip(D3,B3):
            value = [int((b*y).sum()) for y in pre]
            if not any(value):
                continue
            error,sg = propagate(dict(zip(inp,digits)),gates[:gi],True)
            for j,g in enumerate(ROUTES):
                label,sign = fold(paired(error,g))
                for k in range(2):
                    amps[label][k,j] += sign*sg*value[k]
    # Check V0^dagger A anti-Hermitian, using the vacuum auxiliary sector.
    for label,v in amps.items():
        if not any(label[6:]):
            assert not np.any(v[label[:6].count(3)%2])
    return dict(amps),32*den

@lru_cache(None)
def allowed(label):
    # For each Bell pair enumerate the ways to realise its label and track
    # (occupied blocks, parity of number of Y's). The 01 Bell unpreparation
    # is entirely inside block four and preserves this local Hermitian space.
    pool = {(0,0)}
    for j,p in enumerate(label):
        if j<6:
            opts = [(int(p!=0)*(1 if j in [2,3,5] else 2),int(p==3))]
        else:
            opts = []
            for b in range(4):
                a = p^b
                mask = (4 if j<10 else 8)*int(a!=0) | 8*int(b!=0)
                opts.append((mask,int(a==3)^int(b==3)))
        pool={(m|n,f^g) for m,f in pool for n,g in opts if (m|n).bit_count()<=2}
    return {1^p for _,p in pool}  # i times Hermitian Pauli

def local_dictionary(edges,region,full):
    # Encode a physical region Pauli back into the global Bell label. Each
    # Pauli is identifiable because the baseline region is maximally mixed.
    patch = circuit(edges,region)
    names = ["m"+v for v in region]+["e"+e for e in edges if len(set(e)&set(region))==1]
    images = {}
    for name in names:
        for d in range(4):
            state,_ = propagate({name:d},patch)
            before,_ = propagate(state,full,True)
            images[name,d] = fold(before)[0]
    inverse = {(0,)*11:()}
    for name in names:
        inverse = {tuple(x^y for x,y in zip(p,images[name,d])):s+(d,)
                   for p,s in inverse.items() for d in range(4)}
    assert len(inverse) == 4**len(names)
    return patch,inverse

def compute(h,edges,regions):
    full = circuit(edges,"235",True)+sum((circuit(edges,v,True) for v in "014"),[])
    amps,den = build_amplitudes(h,full)
    labels = list(amps)
    # Orthogonal real quadratures of the normalised Choi tangent.
    vectors = np.stack([amps[p] for p in labels])
    assert vectors.dtype==object
    grams = {}
    def add(key,mask,factor):
        v = vectors[np.array(mask,dtype=bool)]
        g = (v.T @ v)*factor
        grams[key] = [[int(a) for a in row] for row in g]
    add("total",[[any(p)]*2 for p in labels],4)
    add("syndrome",[[p[10]!=0]*2 for p in labels],4)
    add("full_nl",[[k not in allowed(p) for k in range(2)] for p in labels],4)
    phys = [propagate(dict(zip(CAN,p)),full)[0] for p in labels]
    for u in regions:
        patch,loc = local_dictionary(edges,u,full)
        mask = []
        for label,state in zip(labels,phys):
            after,_ = propagate(state,patch,True)
            m = tuple(after.get("m"+v,0) for v in u)
            # Frozen leading-log loss keeps Bell excitations on both the
            # recovered logical pair and its complement. Project away the
            # i-Hermitian interaction subspace of the regional decoder.
            local = loc.get(label)
            if local is not None:
                assert local[:len(m)]==m
            if not any(m) or (local is not None and not any(local[len(m):])):
                mask.append([False,False])
            elif local is not None:
                keep = local.count(3)%2
                mask.append([keep==0,keep==1])
            else:
                mask.append([True,True])
        add("ci_"+u,mask,1)
    return grams,den**2,len(amps)

def readH(graph,z):
    spec = SPECS[graph]
    h=np.load(BytesIO(z.read(PREFIX+spec[2])),allow_pickle=False)
    assert h.shape==(6,32,32) and h.dtype==np.dtype("<c16")
    assert sha256(h.tobytes()).hexdigest()==spec[-1]
    assert np.array_equal(h,h.conj().transpose(0,2,1))
    return h
