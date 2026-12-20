"""Polar retraction, entropy evaluation and physical source differences for site 4."""
import numerical_network as net
import numpy as np


SOURCE_STEP = 0.5
def polar(v, a, eps):
    """Retract the actual 65536 by 64 trial matrix, including its full Gram."""
    z = v + eps*a
    lam, u = np.linalg.eigh(z.conj().T @ z)
    net.require(lam[0] > 0, "polar inverse square root")
    y = z @ ((u / np.sqrt(lam)) @ u.conj().T)
    err = net.maximum(y.conj().T @ y - np.eye(64))
    net.require(err < net.TOL, "polar isometry")
    return y, err


def entropy_offset(rho, stats):
    """Return S(rho)-log(d) using eigenvalues u of d*rho-I, in nats.

    Trace normalization gives -mean((1+u)log(1+u)-u). Near zero,
    use the convergent expansion through u^12 to avoid loss of significance.
    For |u|<0.01 its truncation error is bounded by 0.01^13/(12*13*0.99).
    """
    d = len(rho)
    stats["trace_error"] = max(stats["trace_error"], float(abs(rho.trace()-1)))
    stats["hermiticity_error"] = max(stats["hermiticity_error"], net.maximum(rho-rho.conj().T))
    rho = 0.5*(rho + rho.conj().T)/rho.trace().real
    u = np.linalg.eigvalsh(d*rho - np.eye(d))
    stats["min_d_times_eigenvalue"] = min(stats["min_d_times_eigenvalue"], float(1+u[0]))
    net.require(u[0] > -1, "positive density")
    vals = (1+u)*np.log1p(u)-u
    small = np.abs(u) < 0.01
    w = u[small]
    acc = np.zeros_like(w)
    for k in range(12, 1, -1):
        acc = w*acc + (-1)**k/(k*(k-1))
    vals[small] = w*w*acc
    return float(-np.mean(vals))


def proto_offset(rho, vertices, stats):
    dm = 2**len(vertices)
    dq = len(rho)//dm
    m = rho.reshape(dm, dq, dm, dq).trace(axis1=1, axis2=3)
    return entropy_offset(rho, stats) - entropy_offset(m, stats)


def pair_curvature(y, left, right, dims, dec, stats):
    """Joint physical trace followed by product decoding and marginal entropies."""
    both = left + right
    dl, dr = len(dec[left]), len(dec[right])
    d = dl*dr
    amp = net.boundary_rows(y, dims, both)
    # The rows are physical indices. The last logical bits are 4,5.
    # (I+t Z4)/64 produces weights (1+t)/64 and (1-t)/64.
    blocks = []
    for k in range(2):
        part = np.ascontiguousarray(amp[:,:,k,:]).reshape(d,-1)
        blocks.append((part @ part.conj().T)/64)
    del amp, part
    p, q = blocks
    D = dec[both]
    # The joint decoder is in the manuscript's canonical matter/cut order.
    # Obtain the two marginals by ordinary partial trace on physical outputs.
    def difference(t):
        r = (1+t)*p + (1-t)*q
        r4 = r.reshape(dl,dr,dl,dr)
        alpha = dec[left] @ r4.trace(axis1=1, axis2=3) @ dec[left].T
        beta = dec[right] @ r4.trace(axis1=0, axis2=2) @ dec[right].T
        joint = D @ r @ D.T
        return (proto_offset(alpha, left, stats)+proto_offset(beta, right, stats)
                -proto_offset(joint, both, stats))
    h = SOURCE_STEP
    zero = difference(0.)
    coarse = (difference(h)+difference(-h)-2*zero)/h**2
    fine = (difference(h/2)+difference(-h/2)-2*zero)/(h/2)**2
    return (4*fine-coarse)/3, abs(fine-coarse)
