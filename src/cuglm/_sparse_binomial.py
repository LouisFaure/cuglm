"""Bernoulli GLM on a sparse 0/1 matrix on the GPU, without densifying it.

One CUDA kernel evaluates, for every peak at its current coefficients, the deviance, the score
X^T r and the Fisher information X^T W X. Each thread block takes one peak and walks the cells
in tiles: it first marks the peak's nonzero cells of the tile in a bitmap in shared memory (one
CSC column, read once), then passes over every cell of the tile with its exact y.
So a binary matrix needs only indptr and indices, never the dense (cells x peaks) response,
and each cell's terms are computed once, with nothing added for y = 0 and taken back for y = 1
(which would cancel catastrophically for a y = 1 cell deep in the cloglog tail, -log P(y = 0) = m).

Each pass evaluates a candidate step; when it is accepted, the same pass already supplies the
information and score for the next step, so an iteration costs one kernel launch.
The algorithm is the one in _solvers.fit_irls_block (same start, step acceptance, convergence
rule and statuses), and the formulas are those of _families.Binomial._terms.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ._backend import inv
from ._families import Binomial
from ._result import Status
from ._solvers import accept_step, cap_step, least_squares, step_outcome

MAX_COEF = 12  # per-thread accumulators: p (p + 1) / 2 + p + 1 doubles
_THREADS = 256
_TILE_WORDS = 4096  # bitmap words per tile: 16 KiB of shared memory, 131072 cells

_SOURCE = r"""
#define P {p}
#define NH (P * (P + 1) / 2)
#define NOUT (NH + P + 1)
#define CLOGLOG {cloglog}

// One cell, the formulas of _families.Binomial._terms: Fisher weight w, score coefficient s
// (score += s x) and unit deviance d = -2 log P(y). Comparisons, not fmin/fmax, so that a NaN
// eta stays NaN and step halving sees it.
__device__ __forceinline__ void unit(double eta, bool one, double* w, double* s, double* d) {{
#if CLOGLOG
    const double e = eta > 700.0 ? 700.0 : eta;
    const double m = exp(e);
    const double em = expm1(-m);                               // -P(y = 1)
    const double q = m < 0.5 ? 1.0 + em : exp(-m);             // P(y = 0); one exp for small m
    const double r = m < 1e-8 ? 1.0 + 0.5 * m : m / -em;       // m / P(y = 1)
    *w = m * q * r;
    if (one) {{ *s = q * r; *d = 2.0 * (log(r) - e); }}
    else     {{ *s = -m;    *d = 2.0 * m; }}
#else
    const double t = exp(-fabs(eta));
    const double r = 1.0 / (1.0 + t);
    const double p = eta >= 0.0 ? r : t * r;
    const double l1 = log1p(t);
    *w = t * r * r;  // p (1 - p) without cancellation
    if (one) {{ *s = eta >= 0.0 ? t * r : r; *d = 2.0 * ((eta < 0.0 ? -eta : 0.0) + l1); }}  // 1 - p
    else     {{ *s = -p;      *d = 2.0 * ((eta > 0.0 ? eta : 0.0) + l1); }}
#endif
}}

extern "C" __global__ void __launch_bounds__({threads})
binomial_pass(const double* __restrict__ XT, const double* __restrict__ off,
              const long long* __restrict__ indptr, const int* __restrict__ indices,
              const double* __restrict__ B, const int* __restrict__ cols, const int n,
              const int tile_words, double* __restrict__ out)
{{
    extern __shared__ unsigned int bits[];  // tile_words words: the peak's nonzeros in the tile
    __shared__ int n_marked;
    const long long slot = blockIdx.x;
    const int g = cols[slot];
    double b[P];
    #pragma unroll
    for (int k = 0; k < P; ++k) b[k] = B[slot * P + k];
    double acc[NOUT];
    #pragma unroll
    for (int k = 0; k < NOUT; ++k) acc[k] = 0.0;

    long long next = indptr[g];  // first nonzero not yet marked (indices are sorted)
    const long long stop = indptr[g + 1];
    const int tile = tile_words * 32;
    double x[P];
    double w, s, d;
    for (long long base_ = 0; base_ < n; base_ += tile) {{  // 64-bit: base_ + tile may pass 2^31
        const int base = (int)base_;
        const int top = n - base < tile ? n : base + tile;
        for (int k = threadIdx.x; k < tile_words; k += blockDim.x) bits[k] = 0u;
        if (threadIdx.x == 0) n_marked = 0;
        __syncthreads();
        int marked = 0;
        for (long long t = next + threadIdx.x; t < stop; t += blockDim.x) {{
            const int i = indices[t];
            if (i >= top) break;
            atomicOr(&bits[(i - base) >> 5], 1u << ((i - base) & 31));
            ++marked;
        }}
        if (marked) atomicAdd(&n_marked, marked);
        __syncthreads();
        next += n_marked;

        for (int i = base + threadIdx.x; i < top; i += blockDim.x) {{
            double eta = off[i];
            #pragma unroll
            for (int k = 0; k < P; ++k) {{ x[k] = XT[(long long)k * n + i]; eta = fma(x[k], b[k], eta); }}
            const bool one = (bits[(i - base) >> 5] >> ((i - base) & 31)) & 1u;
            unit(eta, one, &w, &s, &d);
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
        __syncthreads();  // bits and n_marked are reset for the next tile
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
    """(indptr, indices) of Y in CSC form on the GPU, as int64 and contiguous int32.

    Checks that every entry is 0 or 1 (after summing duplicates and dropping stored zeros)
    and never modifies Y. SciPy input of any dtype is accepted: duplicates are summed in its
    own dtype on the host, then the values go to the GPU as float32 (CuPy's sparse matrices
    hold only bool and float data). Boolean entries are 1 where any duplicate is True.
    """
    import cupy as cp
    import cupyx.scipy.sparse as cpsp

    caller = Y
    was_bool = Y.dtype == np.bool_
    if not cpsp.issparse(Y):
        if Y.format not in ("csr", "csc"):
            Y = Y.tocsr()  # sums duplicates, in Y's dtype
        if not Y.has_canonical_format:
            Y = Y.copy()
            Y.sum_duplicates()
        if Y.dtype not in (np.float32, np.float64):
            Y = Y.astype(np.float32)
        Y = cpsp.csr_matrix(Y) if Y.format == "csr" else cpsp.csc_matrix(Y)
    elif was_bool:
        Y = Y.astype(cp.float32)
    Y = Y.tocsc()
    if Y is caller and (not Y.has_canonical_format or bool((Y.data == 0).any())):
        Y = Y.copy()
    if not Y.has_canonical_format:
        Y.sum_duplicates()
    if was_bool:
        Y.data = (Y.data != 0).astype(Y.data.dtype)
    if bool((Y.data == 0).any()):
        Y.eliminate_zeros()
    if bool((Y.data != 1).any()):
        raise ValueError("family='binomial' needs a 0/1 response")
    if Y.shape[0] >= 2**31 - 1024:
        raise ValueError("the sparse binomial kernel supports fewer than 2^31 observations")
    return Y.indptr.astype(cp.int64), cp.ascontiguousarray(Y.indices, dtype=cp.int32)


def fit_binomial_sparse(
    indptr, indices, n, X, offset, link, *, tol, max_iter, max_halving, coef_init=None, diverge=True
):
    """Fit every column of a binary CSC matrix given by (indptr, indices) with n rows.

    X is the host design, offset (n,). coef_init and diverge as in fit_irls_block. Returns the
    same per-feature dict as fit_irls_block, as CuPy arrays.
    """
    import cupy as cp

    G = indptr.size - 1
    p = X.shape[1]
    nh = p * (p + 1) // 2
    k_pass = _module(p, link).get_function("binomial_pass")
    tile_words = min(_TILE_WORDS, -(-n // 32))

    Xd = cp.asarray(X, dtype=cp.float64)
    XT = cp.ascontiguousarray(Xd.T)
    x_max = cp.abs(Xd).max(axis=0)
    off = cp.asarray(offset, dtype=cp.float64).reshape(n)
    nnz = cp.diff(indptr)
    all_zero, all_one = nnz == 0, nnz == n
    if not diverge:
        all_zero = all_one = cp.zeros(G, dtype=bool)
    degenerate = all_zero | all_one
    iu = np.triu_indices(p)

    def evaluate(Bs, cols):
        """Deviance, score and information at coefficients Bs (A, p) for peaks cols (A,)."""
        A = len(cols)
        out = cp.empty((A, nh + p + 1))
        if A:
            Bs = cp.ascontiguousarray(Bs, dtype=cp.float64)
            args = (XT, off, indptr, indices, Bs, cols.astype(cp.int32), np.int32(n), np.int32(tile_words), out)
            k_pass((A,), (_THREADS,), args, shared_mem=4 * tile_words)
        H = cp.empty((A, p, p))
        H[:, iu[0], iu[1]] = out[:, :nh]
        H[:, iu[1], iu[0]] = out[:, :nh]
        return out[:, -1].copy(), out[:, nh : nh + p].copy(), H

    # Start as fit_irls_block (initial_coef): least squares on link(rate) - offset, with each
    # peak's rate; with coef_init, the lower-deviance start per peak.
    rate = cp.clip(nnz / n, 0.5 / n, 1.0 - 0.5 / n)
    z = Binomial(link, cp).link_fn(rate)
    u, _ = least_squares(Xd, cp.stack([cp.ones(n), off], axis=1), cp)  # fits of 1 and of the offset
    B = (z[:, None] * u[0][None, :] - u[1][None, :]).copy()
    cols = cp.flatnonzero(~degenerate)
    dev = cp.zeros(G)
    score = cp.zeros((G, p))
    H = cp.broadcast_to(cp.eye(p), (G, p, p)).copy()
    dev[cols], score[cols], H[cols] = evaluate(B[cols], cols)
    warm = cp.zeros(G, dtype=bool)
    if coef_init is not None:
        start = (B.copy(), dev.copy(), score.copy(), H.copy())  # the default start, for retries
        coef_init = cp.asarray(coef_init, dtype=cp.float64)
        c = cols[cp.isfinite(coef_init[cols]).all(axis=1)]
        dev2, score2, H2 = evaluate(coef_init[c], c)
        better = dev2 < dev[c]
        b = c[better]
        B[b], dev[b], score[b], H[b] = coef_init[b], dev2[better], score2[better], H2[better]
        warm[b] = True

    n_iter = cp.zeros(G, dtype=cp.int32)
    status = cp.full(G, Status.MAX_ITER, dtype=cp.int8)

    def iterate(done):
        """Fisher scoring until every feature is done; updates the state arrays in place."""
        for _ in range(max_iter):
            idx = cp.flatnonzero(~done)
            if idx.size == 0:
                break
            Ba, deva, score_a = B[idx], dev[idx], score[idx]
            newton = cp.linalg.solve(H[idx], score_a[:, :, None])[:, :, 0]
            finite = cp.isfinite(newton).all(axis=1)
            newton = cp.where(finite[:, None], newton, 0.0)
            pred = (score_a * newton).sum(axis=1)
            step, capped = cap_step(newton, Ba, x_max, cp)
            B_new = Ba + step
            dev_new, score_new, H_new = evaluate(B_new, idx)

            slack = 1e-12 * (cp.abs(deva) + 0.1)
            frac = cp.ones(idx.size)
            for _ in range(max_halving):
                worse = ~accept_step(dev_new, deva, frac, capped, slack, cp)
                if not bool(worse.any()):
                    break
                j = cp.flatnonzero(worse)
                frac[j] *= 0.5
                B_new[j] = Ba[j] + frac[j, None] * step[j]
                dev_new[j], score_new[j], H_new[j] = evaluate(B_new[j], idx[j])
            ok = accept_step(dev_new, deva, frac, capped, slack, cp)
            accept, conv, stalled = step_outcome(dev_new, deva, pred, frac, ok, finite, tol, cp)

            a = idx[accept]
            B[a], dev[a], score[a], H[a] = B_new[accept], dev_new[accept], score_new[accept], H_new[accept]
            n_iter[idx] += 1
            status[idx[conv]] = Status.CONVERGED
            status[idx[stalled]] = Status.STALLED
            done[idx[conv | stalled]] = True

    iterate(degenerate.copy())

    # As fit_irls_block: warm-started features that stalled or ran out of iterations are
    # refitted from the default start, keeping the lower deviance.
    retry = cp.flatnonzero(warm & ((status == Status.STALLED) | (status == Status.MAX_ITER)))
    if retry.size:
        kept = (B[retry].copy(), dev[retry].copy(), score[retry].copy(), H[retry].copy(), status[retry].copy())
        B[retry], dev[retry], score[retry], H[retry] = (a[retry] for a in start)
        status[retry] = Status.MAX_ITER
        done = cp.ones(G, dtype=bool)
        done[retry] = False
        iterate(done)
        # Keep the warm-started fit unless the refit is lower, or as low and converged.
        worse = (kept[1] < dev[retry]) | ((kept[1] == dev[retry]) & (status[retry] != Status.CONVERGED))
        k = retry[worse]
        B[k], dev[k], score[k], H[k], status[k] = (a[worse] for a in kept)

    cov = inv(H, cp)  # H is at the last accepted coefficients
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
