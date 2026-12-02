"""Bernoulli GLM on a sparse 0/1 matrix on the GPU, without densifying it.

One CUDA kernel evaluates, for every peak at its current coefficients, the deviance, the score
X^T r and the Fisher information X^T W X. Each thread block takes one peak and makes two passes:

  1. over every cell, as if y were 0: the weights w do not depend on y, and neither do the
     y = 0 parts of the score and the deviance;
  2. over the peak's nonzero cells only (one CSC column), adding the y = 1 corrections.

So a binary matrix needs only indptr and indices, never the dense (cells x peaks) response.
Each pass evaluates a candidate step; when it is accepted, the same pass already supplies the
information and score for the next step, so an iteration costs one kernel launch.
The algorithm is the one in _solvers.fit_irls_block (same start, step halving, convergence rule
and statuses), and the formulas are those of _families.Binomial.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ._families import Binomial
from ._result import Status

MAX_COEF = 12  # per-thread accumulators: p (p + 1) / 2 + p + 1 doubles
_THREADS = 256

_SOURCE = r"""
#define P {p}
#define NH (P * (P + 1) / 2)
#define NOUT (NH + P + 1)
#define CLOGLOG {cloglog}
#define EPS 2.220446049250313e-16
#define LOG_EPS (-36.04365338911715)

// y = 0 part of one cell: Fisher weight w, score coefficient s (score += s x), deviance d.
// y = 1 adds ds to the score coefficient and dd to the deviance.
__device__ __forceinline__ void unit(double eta, double* w, double* s, double* d, double* ds, double* dd, bool one) {{
#if CLOGLOG
    const double m = exp(fmin(eta, 700.0));
    const double em1 = expm1(-m);
    const double p = fmin(fmax(-em1, EPS), 1.0 - EPS);
    const double dv = m / p;
    // log P(y = 0) = -m unless p was clipped.
    const double lq = (p > EPS && p < 1.0 - EPS) ? -m : log1p(-p);
    *w = fmax(m * (1.0 + em1), EPS) * dv;
    *s = -p * dv;
    *d = -2.0 * lq;
    if (one) {{ *ds = dv; *dd = -2.0 * (log(p) - lq); }}
#else
    // |eta| <= 30 keeps p (1 - p) >= 9e-14, above the eps floor, so d / v = 1 and w = v.
    const double e = fmin(fmax(eta, -30.0), 30.0);
    const double t = exp(-fabs(e));
    const double r = 1.0 / (1.0 + t);
    const double p = e >= 0.0 ? r : t * r;
    *w = p * (1.0 - p);
    *s = -p;
    *d = 2.0 * (fmax(e, 0.0) + log1p(t));
    if (one) {{ *ds = 1.0; *dd = -2.0 * e; }}
#endif
}}

extern "C" __global__ void __launch_bounds__({threads})
binomial_pass(const double* __restrict__ XT, const double* __restrict__ off,
              const long long* __restrict__ indptr, const int* __restrict__ indices,
              const double* __restrict__ B, const int* __restrict__ cols, const int n,
              double* __restrict__ out)
{{
    const long long slot = blockIdx.x;
    const int g = cols[slot];
    double b[P];
    #pragma unroll
    for (int k = 0; k < P; ++k) b[k] = B[slot * P + k];
    double acc[NOUT];
    #pragma unroll
    for (int k = 0; k < NOUT; ++k) acc[k] = 0.0;

    double x[P];
    double w, s, d, ds, dd;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {{
        double eta = off[i];
        #pragma unroll
        for (int k = 0; k < P; ++k) {{ x[k] = XT[(long long)k * n + i]; eta = fma(x[k], b[k], eta); }}
        unit(eta, &w, &s, &d, &ds, &dd, false);
        int h = 0;
        #pragma unroll
        for (int j = 0; j < P; ++j) {{
            const double wx = w * x[j];
            #pragma unroll
            for (int k = j; k < P; ++k) {{ acc[h] = fma(wx, x[k], acc[h]); ++h; }}
        }}
        #pragma unroll
        for (int k = 0; k < P; ++k) acc[NH + k] = fma(s, x[k], acc[NH + k]);
        acc[NOUT - 1] += d;
    }}
    const long long stop = indptr[g + 1];
    for (long long t = indptr[g] + threadIdx.x; t < stop; t += blockDim.x) {{
        const int i = indices[t];
        double eta = off[i];
        #pragma unroll
        for (int k = 0; k < P; ++k) {{ x[k] = XT[(long long)k * n + i]; eta = fma(x[k], b[k], eta); }}
        unit(eta, &w, &s, &d, &ds, &dd, true);
        #pragma unroll
        for (int k = 0; k < P; ++k) acc[NH + k] = fma(ds, x[k], acc[NH + k]);
        acc[NOUT - 1] += dd;
    }}

    // Block reduction: warp shuffles, then one partial per warp in shared memory.
    __shared__ double partial[NOUT][{threads} / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < NOUT; ++k) {{
        double v = acc[k];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) partial[k][warp] = v;
    }}
    __syncthreads();
    for (int k = threadIdx.x; k < NOUT; k += blockDim.x) {{
        double v = 0.0;
        #pragma unroll
        for (int q = 0; q < {threads} / 32; ++q) v += partial[k][q];
        out[slot * NOUT + k] = v;
    }}
}}
"""


@cache
def _module(p: int, link: str):
    import cupy as cp

    src = _SOURCE.format(p=p, cloglog=int(link == "cloglog"), threads=_THREADS)
    return cp.RawModule(code=src, options=("-std=c++17",))


def as_binary_csc(Y):
    """Y as a CuPy CSC matrix with every stored value 1. Converts on the GPU."""
    import cupyx.scipy.sparse as cpsp

    if not cpsp.issparse(Y):
        Y = cpsp.csr_matrix(Y) if Y.format == "csr" else cpsp.csc_matrix(Y)
    Y = Y.tocsc()
    if not Y.has_canonical_format:
        Y.sum_duplicates()
    if bool((Y.data == 0).any()):
        Y.eliminate_zeros()
    if bool((Y.data != 1).any()):
        raise ValueError("family='binomial' needs a 0/1 response")
    return Y


def fit_binomial_sparse(Y, X, offset, link, *, tol, max_iter, max_halving, coef_init=None):
    """Fit every column of the binary CSC matrix Y (CuPy). X is the host design, offset (n,).

    Returns the same per-feature dict as fit_irls_block, as CuPy arrays.
    """
    import cupy as cp

    n, G = Y.shape
    p = X.shape[1]
    nh = p * (p + 1) // 2
    mod = _module(p, link)
    k_pass = mod.get_function("binomial_pass")

    Xd = cp.asarray(X, dtype=cp.float64)
    XT = cp.ascontiguousarray(Xd.T)
    off = cp.asarray(offset, dtype=cp.float64).reshape(n)
    indptr = Y.indptr.astype(cp.int64)
    indices = Y.indices.astype(cp.int32, copy=False)
    nnz = cp.diff(indptr)
    all_zero, all_one = nnz == 0, nnz == n
    degenerate = all_zero | all_one

    # Start as fit_irls_block: least squares on link(rate) - offset, rate = each peak's mean.
    rate = cp.clip(nnz / n, 0.5 / n, 1.0 - 0.5 / n)
    z = Binomial(link, cp).link_fn(rate)
    rhs = z[:, None] * Xd.sum(axis=0)[None, :] - (off @ Xd)[None, :]
    B = cp.linalg.solve(Xd.T @ Xd, rhs.T).T.copy()
    if coef_init is not None:
        coef_init = cp.asarray(coef_init)
        B = cp.where(cp.isfinite(coef_init), coef_init, B)

    iu = np.triu_indices(p)

    def evaluate(Bs, cols):
        """Deviance, score and information at coefficients Bs (A, p) for peaks cols (A,)."""
        A = len(cols)
        out = cp.empty((A, nh + p + 1))
        if A:
            Bs = cp.ascontiguousarray(Bs, dtype=cp.float64)
            k_pass((A,), (_THREADS,), (XT, off, indptr, indices, Bs, cols.astype(cp.int32), np.int32(n), out))
        H = cp.empty((A, p, p))
        H[:, iu[0], iu[1]] = out[:, :nh]
        H[:, iu[1], iu[0]] = out[:, :nh]
        return out[:, -1].copy(), out[:, nh : nh + p].copy(), H

    cols = cp.flatnonzero(~degenerate)
    dev = cp.zeros(G)
    score = cp.zeros((G, p))
    H = cp.broadcast_to(cp.eye(p), (G, p, p)).copy()
    dev[cols], score[cols], H[cols] = evaluate(B[cols], cols)

    n_iter = cp.zeros(G, dtype=cp.int32)
    status = cp.full(G, Status.MAX_ITER, dtype=cp.int8)
    done = degenerate.copy()
    for _ in range(max_iter):
        idx = cp.flatnonzero(~done)
        if idx.size == 0:
            break
        Ba, deva = B[idx], dev[idx]
        step = cp.linalg.solve(H[idx], score[idx][:, :, None])[:, :, 0]
        step = cp.where(cp.isfinite(step).all(axis=1)[:, None], step, 0.0)
        B_new = Ba + step
        dev_new, score_new, H_new = evaluate(B_new, idx)

        slack = 1e-12 * (cp.abs(deva) + 0.1)
        frac = cp.ones(idx.size)
        for _ in range(max_halving):
            worse = ~(dev_new - deva <= slack)
            if not bool(worse.any()):
                break
            j = cp.flatnonzero(worse)
            frac[j] *= 0.5
            B_new[j] = Ba[j] + frac[j, None] * step[j]
            dev_new[j], score_new[j], H_new[j] = evaluate(B_new[j], idx[j])
        stalled = ~(dev_new - deva <= slack)
        accept = ~stalled

        a = idx[accept]
        B[a], dev[a], score[a], H[a] = B_new[accept], dev_new[accept], score_new[accept], H_new[accept]
        n_iter[idx] += 1
        converged = accept & (cp.abs(dev_new - deva) / (cp.abs(dev_new) + 0.1) < tol)
        status[idx[converged]] = Status.CONVERGED
        status[idx[stalled]] = Status.STALLED
        done[idx[converged | stalled]] = True

    cov = cp.linalg.inv(H)  # H is at the last accepted coefficients
    B[degenerate] = cp.nan
    cov[degenerate] = cp.nan
    dev[degenerate] = 0.0
    status[all_zero] = Status.ALL_ZERO
    status[all_one] = Status.ALL_ONE
    return {
        "coef": B,
        "cov": cov,
        "deviance": dev,
        "loglik": -0.5 * dev,
        "scale": cp.ones(G),
        "n_iter": n_iter,
        "status": status,
    }
