"""Per-block solvers. Each takes a dense (n_obs, n_block) response on the device.

The log-link solver is batched Fisher scoring: every feature in the block takes its own
Newton step on the same iteration, with its own p x p system solved in one batched call.
Features drop out of the batch as they converge, so late iterations only touch stragglers.
"""

from __future__ import annotations

import math

import numpy as np

from ._result import Status

CONVERGED = Status.CONVERGED
MAX_ITER = Status.MAX_ITER
ALL_ZERO = Status.ALL_ZERO
STALLED = Status.STALLED
ALL_ONE = Status.ALL_ONE


def _batched_xtwx(X_outer, w, p):
    """X^T diag(w_g) X for every column g of w, as one GEMM: (n, p*p)^T @ (n, G)."""
    return (X_outer.T @ w).T.reshape(-1, p, p)


def _offset_cols(offset, idx):
    return offset if offset.shape[1] == 1 else offset[:, idx]


def fit_gaussian_block(Y, X, offset, xp):
    n, p = X.shape
    Z = Y - offset
    XtX = X.T @ X
    XtX_inv = xp.linalg.inv(XtX)
    B = xp.linalg.solve(XtX, X.T @ Z).T  # (G, p)
    resid = Z - X @ B.T
    rss = (resid * resid).sum(axis=0)
    scale = rss / (n - p)
    cov = scale[:, None, None] * XtX_inv[None, :, :]
    loglik = -0.5 * n * (xp.log(2.0 * math.pi * rss / n) + 1.0)
    G = Y.shape[1]
    return {
        "coef": B,
        "cov": cov,
        "deviance": rss,
        "loglik": loglik,
        "scale": scale,
        "n_iter": xp.ones(G, dtype=xp.int32),
        "status": xp.zeros(G, dtype=xp.int8),
    }


def fit_irls_block(Y, X, X_outer, offset, family, *, tol, max_iter, max_halving, xp, B_init=None):
    """Fisher scoring for a non-Gaussian family (see _families) on one block of features.

    Returns the per-feature results and, under "mu", the (n_obs, G) fitted means.
    B_init warm-starts the coefficients (rows of all-zero features are ignored).
    """
    n, p = X.shape
    G = Y.shape[1]
    all_zero = (Y > 0).sum(axis=0) == 0
    # Binomial only: every y is 1, the mirror image of all-zero.
    all_one = (Y == 1).all(axis=0) if family.bounded else xp.zeros(G, dtype=bool)
    degenerate = all_zero | all_one

    # Start from least squares on the link of a smoothed response, one solve for all features.
    XtX = X.T @ X
    B = xp.linalg.solve(XtX, X.T @ (family.init_eta(Y) - offset)).T  # (G, p)
    if B_init is not None:
        B = xp.where(xp.isfinite(B_init), B_init, B)
    eta = X @ B.T + offset
    mu = family.mean(eta)
    dev = family.deviance(Y, eta, mu)

    n_iter = xp.zeros(G, dtype=xp.int32)
    status = xp.full(G, MAX_ITER, dtype=xp.int8)
    done = degenerate.copy()

    for _ in range(max_iter):
        idx = xp.flatnonzero(~done)
        if idx.size == 0:
            break
        fam = family.take(idx)
        Ya, mua, Ba, deva = Y[:, idx], mu[:, idx], B[idx], dev[idx]
        offa = _offset_cols(offset, idx)

        w, resid = fam.weights_and_resid(Ya, X @ Ba.T + offa, mua)
        H = _batched_xtwx(X_outer, w, p)
        score = (X.T @ resid).T
        step = xp.linalg.solve(H, score[:, :, None])[:, :, 0]
        step = xp.where(xp.isfinite(step).all(axis=1)[:, None], step, 0.0)

        B_new = Ba + step
        eta_new = X @ B_new.T + offa
        mu_new = fam.mean(eta_new)
        dev_new = fam.deviance(Ya, eta_new, mu_new)

        # Halve the step of each feature whose deviance went up (or is not finite).
        slack = 1e-12 * (xp.abs(deva) + 0.1)
        frac = xp.ones(idx.size)
        for _ in range(max_halving):
            worse = ~(dev_new - deva <= slack)
            if not bool(worse.any()):
                break
            j = xp.flatnonzero(worse)
            frac[j] *= 0.5
            B_j = Ba[j] + frac[j, None] * step[j]
            eta_j = X @ B_j.T + _offset_cols(offa, j)
            mu_j = family.take(idx[j]).mean(eta_j)
            B_new[j] = B_j
            mu_new[:, j] = mu_j
            dev_new[j] = family.take(idx[j]).deviance(Ya[:, j], eta_j, mu_j)
        stalled = ~(dev_new - deva <= slack)

        accept = ~stalled
        B[idx] = xp.where(accept[:, None], B_new, Ba)
        mu[:, idx] = xp.where(accept[None, :], mu_new, mua)
        dev[idx] = xp.where(accept, dev_new, deva)
        n_iter[idx] += 1

        converged = accept & (xp.abs(dev_new - deva) / (xp.abs(dev_new) + 0.1) < tol)
        status[idx[converged]] = CONVERGED
        status[idx[stalled]] = STALLED
        done[idx[converged | stalled]] = True

    # Covariance at the final fit: the inverse Fisher information (scale 1).
    eta = X @ B.T + offset
    w, _ = family.weights_and_resid(Y, eta, mu)
    H = _batched_xtwx(X_outer, w, p)
    H = xp.where(degenerate[:, None, None], xp.eye(p)[None], H)
    cov = xp.linalg.inv(H)

    loglik = family.loglik(Y, eta, mu)
    # All-zero (all-one) features: the likelihood's supremum is at mu -> 0 (p -> 1), where it is 1.
    loglik[degenerate] = 0.0
    B[degenerate] = np.nan
    cov[degenerate] = np.nan
    dev[degenerate] = 0.0
    status[all_zero] = ALL_ZERO
    status[all_one] = ALL_ONE
    return {
        "coef": B,
        "cov": cov,
        "deviance": dev,
        "loglik": loglik,
        "scale": xp.ones(G),
        "n_iter": n_iter,
        "status": status,
        "mu": mu,
    }
