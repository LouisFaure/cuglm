"""Per-block solvers. Each takes a dense (n_obs, n_block) response on the device.

The log-link solver is batched Fisher scoring: every feature in the block takes its own
Newton step on the same iteration, with its own p x p system solved in one batched call.
Features drop out of the batch as they converge, so late iterations only touch stragglers.
"""

from __future__ import annotations

import math

import numpy as np

from ._families import irls_weights, nb_deviance, nb_loglik
from ._result import Status

CONVERGED = Status.CONVERGED
MAX_ITER = Status.MAX_ITER
ALL_ZERO = Status.ALL_ZERO
STALLED = Status.STALLED

# exp() is evaluated on eta clipped to this range (mu from 1e-50 to 1e50, as in glmGamPoi).
_ETA_MIN = math.log(1e-50)
_ETA_MAX = math.log(1e50)


def _mu(eta, xp):
    return xp.exp(xp.clip(eta, _ETA_MIN, _ETA_MAX))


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


def fit_loglink_block(Y, X, X_outer, offset, alpha, *, tol, max_iter, max_halving, xp):
    """Poisson (alpha = 0) or NB (alpha > 0) with a log link and fixed alpha per feature."""
    n, p = X.shape
    G = Y.shape[1]
    all_zero = (Y > 0).sum(axis=0) == 0

    # Start from least squares on log(y + 0.5) - offset, one solve shared by all features.
    XtX = X.T @ X
    B = xp.linalg.solve(XtX, X.T @ (xp.log(Y + 0.5) - offset)).T  # (G, p)
    mu = _mu(X @ B.T + offset, xp)
    dev = nb_deviance(Y, mu, alpha, xp)

    n_iter = xp.zeros(G, dtype=xp.int32)
    status = xp.full(G, MAX_ITER, dtype=xp.int8)
    done = all_zero.copy()

    for _ in range(max_iter):
        idx = xp.flatnonzero(~done)
        if idx.size == 0:
            break
        Ya, mua, aa, Ba, deva = Y[:, idx], mu[:, idx], alpha[idx], B[idx], dev[idx]
        offa = _offset_cols(offset, idx)

        H = _batched_xtwx(X_outer, irls_weights(mua, aa), p)
        score = (X.T @ ((Ya - mua) / (1.0 + aa[None, :] * mua))).T
        step = xp.linalg.solve(H, score[:, :, None])[:, :, 0]
        step = xp.where(xp.isfinite(step).all(axis=1)[:, None], step, 0.0)

        B_new = Ba + step
        mu_new = _mu(X @ B_new.T + offa, xp)
        dev_new = nb_deviance(Ya, mu_new, aa, xp)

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
            mu_j = _mu(X @ B_j.T + _offset_cols(offa, j), xp)
            B_new[j] = B_j
            mu_new[:, j] = mu_j
            dev_new[j] = nb_deviance(Ya[:, j], mu_j, aa[j], xp)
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

    # Covariance at the final fit: the inverse Fisher information (dispersion fixed, scale 1).
    H = _batched_xtwx(X_outer, irls_weights(mu, alpha), p)
    H = xp.where(all_zero[:, None, None], xp.eye(p)[None], H)
    cov = xp.linalg.inv(H)

    loglik = nb_loglik(Y, mu, alpha, xp)
    # All-zero features: the likelihood's supremum is at mu -> 0, where P(y = 0) -> 1.
    loglik[all_zero] = 0.0
    B[all_zero] = np.nan
    cov[all_zero] = np.nan
    dev[all_zero] = 0.0
    status[all_zero] = ALL_ZERO
    return {
        "coef": B,
        "cov": cov,
        "deviance": dev,
        "loglik": loglik,
        "scale": xp.ones(G),
        "n_iter": n_iter,
        "status": status,
    }
