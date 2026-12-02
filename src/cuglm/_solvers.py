"""Per-block solvers. Each takes a dense (n_obs, n_block) response on the device.

The log-link solver is batched Fisher scoring: every feature in the block takes its own
Newton step on the same iteration, with its own p x p system solved in one batched call.
Features drop out of the batch as they converge, so late iterations only touch stragglers.
"""

from __future__ import annotations

import math

import numpy as np

from ._backend import inv, solve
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


def least_squares(X, Z, xp):
    """(B, R) with B (G, p) the least-squares fit of every column of Z on X, through the QR
    factorisation X = QR: forming X^T X would square the condition number of X."""
    Q, R = xp.linalg.qr(X)
    return xp.linalg.solve(R, Q.T @ Z).T, R


def fit_gaussian_block(Y, X, offset, xp):
    n, p = X.shape
    Z = Y - offset
    B, R = least_squares(X, Z, xp)  # (G, p)
    R_inv = xp.linalg.inv(R)
    XtX_inv = R_inv @ R_inv.T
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


def initial_coef(Y, X, offset, family, xp, B_init=None):
    """Starting coefficients and their (eta, mu, deviance).

    The default start is least squares on the link of a smoothed response, one solve for all
    features. A family may offer a second, flat start (the NB family: every observation at
    the feature's mean rate); each feature keeps whichever has the lower deviance. For a
    sparse count vector with a few large values, least squares on log(y + 0.5) starts far
    below its mean, and the first Fisher step overshoots by as much.
    With B_init, the same choice is made against it: a warm start far in a link's saturated
    tail (as when lrt() projects a separated full fit) can be worse than the default, and
    Newton steps from there can stall on the flat part. Rows of B_init with any NaN use the
    default start. Also returns which features took B_init.
    """
    B, _ = least_squares(X, family.init_eta(Y) - offset, xp)  # (G, p)
    eta = X @ B.T + offset
    mu = family.mean(eta)
    dev = family.deviance(Y, eta, mu)

    def keep_lower(B, mu, dev, B2, rows):
        eta2 = X @ B2.T + offset
        mu2 = family.mean(eta2)
        dev2 = family.deviance(Y, eta2, mu2)
        better = rows & (dev2 < dev)
        return (
            xp.where(better[:, None], B2, B), xp.where(better[None, :], mu2, mu), xp.where(better, dev2, dev), better,
        )  # fmt: skip

    flat = family.flat_eta(Y, offset)
    if flat is not None:
        u, _ = least_squares(X, xp.ones((X.shape[0], 1)), xp)  # coefficients of a constant
        B, mu, dev, _ = keep_lower(B, mu, dev, flat[:, None] * u, xp.ones(Y.shape[1], dtype=bool))
    better = xp.zeros(Y.shape[1], dtype=bool)
    if B_init is not None:
        rows = xp.isfinite(B_init).all(axis=1)
        B, mu, dev, better = keep_lower(B, mu, dev, xp.where(rows[:, None], B_init, B), rows)
    return B, mu, dev, better


def converged(dev_new, dev_old, pred, tol, xp):
    """R's rule |dev - dev_old| / (|dev| + 0.1) < tol, and the Newton step's predicted decrease
    pred = score . step = s^T H^-1 s small as well. Near an optimum the quadratic model holds
    and the two agree; where the deviance stops moving while the score does not (a step cut
    down by halving or by the cap), only the first holds and the fit carries on.
    pred must be finite and non-negative: an information matrix made indefinite by rounding
    gives pred < 0, which says nothing about being near an optimum."""
    scale = xp.abs(dev_new) + 0.1
    return (xp.abs(dev_new - dev_old) / scale < tol) & valid_pred(pred, xp) & (pred / scale < _PRED_FACTOR * tol)


def valid_pred(pred, xp):
    return xp.isfinite(pred) & (pred >= 0)


_PRED_FACTOR = 10.0
_MICRO_STEP = 2.0**-10  # a step halved below this fraction that gains less than tol: STALLED
# Limit on the change of the linear predictor in one step, at least MAX_ETA_STEP and at least
# the current size of X beta. An undamped Fisher step can overshoot by hundreds where the
# deviance grows only linearly in eta (NB at large alpha, a cloglog y = 0 with a large offset),
# and from there every later step moves back by about 1. Scaling with the current size keeps
# the geometric growth of the coefficients under separation, where each Newton step about
# doubles them.
MAX_ETA_STEP = 10.0


def cap_step(step, B, x_max, xp):
    """The step scaled so that sum_k |step_k| max_i |x_ik|, a bound on max_i |x_i . step|, is at
    most max(MAX_ETA_STEP, the same bound for B). Returns (step, whether it was scaled)."""
    reach = xp.abs(step) @ x_max
    limit = xp.maximum(MAX_ETA_STEP, xp.abs(B) @ x_max)
    factor = xp.minimum(1.0, limit / xp.where(reach > 0, reach, 1.0))
    return step * factor[:, None], factor < 1.0


def accept_step(dev_new, dev_old, frac, capped, slack, xp):
    """A full Newton step may raise the deviance by rounding (slack); a halved or capped step
    must lower it, or repeated halvings would accept steps of no length and call that
    convergence."""
    full = (frac == 1.0) & ~capped
    return xp.where(full, dev_new - dev_old <= slack, dev_new < dev_old)


def step_outcome(dev_new, dev_old, pred, frac, ok, finite, tol, xp):
    """(accepted, converged, stalled) for one Fisher-scoring iteration.

    No acceptable step: converged if the Newton step itself predicts a decrease below tol (at
    the optimum, rounding in the deviance can exceed the slack), stalled otherwise. An accepted
    step: converged by converged(); stalled if it was cut below _MICRO_STEP and gained less
    than tol, since the next iteration would do the same.
    """
    scale = xp.abs(dev_old) + 0.1
    accept = ok & finite
    at_opt = finite & ~ok & valid_pred(pred, xp) & (pred / scale < tol)
    conv = (accept & converged(dev_new, dev_old, pred, tol, xp)) | at_opt
    micro = accept & ~conv & (frac < _MICRO_STEP) & ((dev_old - dev_new) / scale < tol)
    stalled = (~accept & ~at_opt) | micro
    return accept, conv, stalled


def fit_irls_block(Y, X, X_outer, offset, family, *, tol, max_iter, max_halving, xp, B_init=None, diverge=True):
    """Fisher scoring for a non-Gaussian family (see _families) on one block of features.

    Returns the per-feature results and, under "mu", the (n_obs, G) fitted means.
    B_init warm-starts the coefficients (see initial_coef). diverge: whether the design lets
    an all-zero (all-one) response send eta to -inf (+inf); see _backend.can_diverge.
    """
    n, p = X.shape
    G = Y.shape[1]
    all_zero = (Y > 0).sum(axis=0) == 0
    # Binomial only: every y is 1, the mirror image of all-zero.
    all_one = (Y == 1).all(axis=0) if family.bounded else xp.zeros(G, dtype=bool)
    if not diverge:
        all_zero = all_one = xp.zeros(G, dtype=bool)
    degenerate = all_zero | all_one

    B, mu, dev, warm = initial_coef(Y, X, offset, family, xp, B_init)
    x_max = xp.abs(X).max(axis=0)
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
        newton = solve(H, score[:, :, None], xp)[:, :, 0]
        finite = xp.isfinite(newton).all(axis=1)
        newton = xp.where(finite[:, None], newton, 0.0)
        pred = (score * newton).sum(axis=1)
        step, capped = cap_step(newton, Ba, x_max, xp)

        B_new = Ba + step
        eta_new = X @ B_new.T + offa
        mu_new = fam.mean(eta_new)
        dev_new = fam.deviance(Ya, eta_new, mu_new)

        # Halve the step of each feature whose deviance went up (or is not finite).
        slack = 1e-12 * (xp.abs(deva) + 0.1)
        frac = xp.ones(idx.size)
        for _ in range(max_halving):
            worse = ~accept_step(dev_new, deva, frac, capped, slack, xp)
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
        ok = accept_step(dev_new, deva, frac, capped, slack, xp)
        # A failed solve (singular information) cannot make progress: stalled, not converged.
        accept, conv, stalled = step_outcome(dev_new, deva, pred, frac, ok, finite, tol, xp)

        B[idx] = xp.where(accept[:, None], B_new, Ba)
        mu[:, idx] = xp.where(accept[None, :], mu_new, mua)
        dev[idx] = xp.where(accept, dev_new, deva)
        n_iter[idx] += 1
        status[idx[conv]] = CONVERGED
        status[idx[stalled]] = STALLED
        done[idx[conv | stalled]] = True

    # A warm start can still lead onto a flat stretch of the likelihood (a misclassified cell
    # in a saturated tail) where the fit stalls. Refit those features from the default start
    # and keep whichever fit reaches the lower deviance.
    retry = xp.flatnonzero(warm & ((status == STALLED) | (status == MAX_ITER)))
    if retry.size:
        r = fit_irls_block(
            Y[:, retry], X, X_outer, _offset_cols(offset, retry), family.take(retry),
            tol=tol, max_iter=max_iter, max_halving=max_halving, xp=xp, diverge=diverge,
        )  # fmt: skip
        # Ties go to the refit when it converged.
        better = (r["deviance"] < dev[retry]) | ((r["deviance"] == dev[retry]) & (r["status"] == CONVERGED))
        k = retry[better]
        B[k], dev[k], status[k] = r["coef"][better], r["deviance"][better], r["status"][better]
        mu[:, k] = r["mu"][:, better]
        n_iter[retry] += r["n_iter"]

    # Covariance at the final fit: the inverse Fisher information (scale 1).
    eta = X @ B.T + offset
    w, _ = family.weights_and_resid(Y, eta, mu)
    H = _batched_xtwx(X_outer, w, p)
    H = xp.where(degenerate[:, None, None], xp.eye(p)[None], H)
    cov = inv(H, xp)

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
