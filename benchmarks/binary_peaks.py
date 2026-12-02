"""Stress test: Bernoulli GLM on a sparse ATAC-like binary matrix, GPU only.

    python -u benchmarks/binary_peaks.py --cells 100000 --peaks 300000

The matrix is simulated on the GPU, one block of peaks at a time, and never exists densely:
P(open) = 1 - exp(-depth_i * rate_g * exp(group effect)), the cloglog model, with depth
log-normal across cells and rate log-normal across peaks, scaled to the requested density.
Design: intercept, group, a continuous covariate, batch. size_factors = depth.
"""

from __future__ import annotations

import argparse
import time

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np

import cuglm


def simulate(n_cells, n_peaks, density, seed=0, block=4096):
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, n_cells).astype(float)
    X = np.column_stack([np.ones(n_cells), group, rng.normal(size=n_cells), rng.integers(0, 2, n_cells)])
    depth = np.exp(rng.normal(scale=0.6, size=n_cells))
    depth /= np.exp(np.log(depth).mean())
    rate = np.exp(rng.normal(scale=1.0, size=n_peaks))
    effect = np.where(rng.random(n_peaks) < 0.1, rng.normal(scale=0.5, size=n_peaks), 0.0)
    # Scale the rates so the mean P(open) is about `density`.
    rate *= -np.log1p(-density) / np.median(rate) / np.mean(depth) / 1.3

    gen = cp.random.default_rng(seed)
    depth_d, group_d = cp.asarray(depth), cp.asarray(group)
    indices, counts = [], []
    for start in range(0, n_peaks, block):
        stop = min(start + block, n_peaks)
        lam = cp.asarray(rate[start:stop])[None, :] * cp.exp(group_d[:, None] * cp.asarray(effect[start:stop])[None, :])
        p_open = -cp.expm1(-depth_d[:, None] * lam)
        hit = gen.random((n_cells, stop - start), dtype=cp.float32) < p_open.astype(cp.float32)
        del lam, p_open
        _, rows = cp.nonzero(hit.T)  # column-major: sorted by peak, then cell
        counts.append(hit.sum(axis=0))
        indices.append(rows.astype(cp.int32))
        del hit
    counts = cp.concatenate(counts)
    indptr = cp.concatenate([cp.zeros(1, cp.int64), cp.cumsum(counts, dtype=cp.int64)])
    indices = cp.concatenate(indices)
    data = cp.ones(indices.size, dtype=cp.float32)
    Y = cpsp.csc_matrix((data, indices, indptr), shape=(n_cells, n_peaks))
    return Y, X, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=100_000)
    ap.add_argument("--peaks", type=int, default=300_000)
    ap.add_argument("--density", type=float, default=0.03)
    ap.add_argument("--link", default="logit", choices=["logit", "cloglog"])
    ap.add_argument("--lrt", action="store_true", help="also run the LRT for the group coefficient")
    ap.add_argument("--check", type=int, default=500, help="peaks to refit on the dense path and compare (0: none)")
    args = ap.parse_args()

    t = time.perf_counter()
    Y, X, depth = simulate(args.cells, args.peaks, args.density)
    cp.cuda.Device().synchronize()
    print(f"simulated {Y.shape} nnz={Y.nnz:.3g} density={Y.nnz / (Y.shape[0] * Y.shape[1]):.4f} "
          f"in {time.perf_counter() - t:.1f}s", flush=True)  # fmt: skip

    # Warm-up compiles the kernel for this design size and link.
    cuglm.fit(Y[:, :64], X, family="binomial", link=args.link, size_factors=depth, device="gpu")

    t = time.perf_counter()
    res = cuglm.fit(Y, X, family="binomial", link=args.link, size_factors=depth, device="gpu")
    cp.cuda.Device().synchronize()
    fit_s = time.perf_counter() - t
    pairs = Y.shape[0] * Y.shape[1]
    passes = res.n_iter.mean() + 1  # one kernel pass per iteration, plus the start
    rate = pairs * passes / fit_s / 1e9
    print(f"fit {fit_s:.1f}s  iterations mean {passes - 1:.2f} max {res.n_iter.max()}  {rate:.1f} G cell-peaks/s")
    print("status counts", dict(zip(*np.unique(res.status, return_counts=True), strict=True)))
    print("peak GPU memory (pool) GB", cp.get_default_memory_pool().total_bytes() / 1e9)
    if args.check:
        # The same peaks through the dense block path: an independent implementation.
        sel = np.sort(np.random.default_rng(1).choice(Y.shape[1], min(args.check, Y.shape[1]), replace=False))
        ref = cuglm.fit(Y[:, sel].toarray(), X, family="binomial", link=args.link, size_factors=depth, device="gpu")
        ok = np.isfinite(ref.coef).all(axis=1) & (np.abs(ref.coef).max(axis=1) < 10)
        err = np.abs((res.coef[sel] - ref.coef) / ref.se)[ok].max(initial=0.0)
        dev = (np.abs(res.deviance[sel] - ref.deviance) / (np.abs(ref.deviance) + 0.1)).max()
        same = (res.status[sel] == ref.status).all()
        print(f"check vs dense path on {len(sel)} peaks ({ok.sum()} identified): max |coef diff| / SE {err:.1e}, "
              f"max relative deviance diff {dev:.1e}, same status {same}")  # fmt: skip
        assert err < 1e-6 and dev < 1e-9 and same, "sparse kernel disagrees with the dense path"
    if args.lrt:
        t = time.perf_counter()
        lrt = res.lrt(X[:, [0, 2, 3]])
        print(f"lrt {time.perf_counter() - t:.1f}s  p<0.01: {(lrt['pvalue'] < 0.01).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
