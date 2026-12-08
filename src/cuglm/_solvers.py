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


def make_x_outer(X, xp):
    """Upper-triangular pairwise products ``(n, p*(p+1)//2)`` and a symmetric ``(p*p,)`` gather map."""
    n, p = X.shape
    tri_i, tri_j = np.triu_indices(p)
    # Map every (i, j) entry of the symmetric p x p matrix to its upper-triangle column in X_triu.
    lookup = np.empty((p, p), dtype=np.intp)
    idx = np.arange(tri_i.size, dtype=np.intp)
    lookup[tri_i, tri_j] = idx
    lookup[tri_j, tri_i] = idx
    # Fill row by row with broadcast views so peak memory stays at one (n, p*(p+1)//2) array.
    X_triu = xp.empty((n, tri_i.size), dtype=X.dtype)
    off = 0
    for i in range(p):
        m = p - i
        X_triu[:, off : off + m] = X[:, i : i + 1] * X[:, i:]
        off += m
    return X_triu, xp.asarray(lookup.ravel())


def _batched_xtwx(X_outer, w, p):
    """X^T diag(w_g) X for every column g of w via one symmetric upper-triangle GEMM.

    Accepts either the tuple returned by ``make_x_outer`` or a raw ``(n, p*p)`` outer-product
    array (kept for direct callers and unit tests).
    """
    if not isinstance(X_outer, tuple):
        return (X_outer.T @ w).T.reshape(-1, p, p)
    X_triu, lookup = X_outer
    if lookup.size != p * p:
        raise ValueError(f"X_outer lookup has {lookup.size} entries, expected {p * p} for p={p}")
    return (X_triu.T @ w).T[:, lookup].reshape(-1, p, p)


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


def initial_coef(Y, X, offset, family, xp, B_init=None, use_flat=True):
    """Starting coefficients and their (eta, mu, deviance).

    The default start is least squares on the link of a smoothed response, one solve for all
    features. A family may offer a second, flat start (the NB family: every observation at
    the feature's mean rate); each feature keeps whichever has the lower deviance. For a
    sparse count vector with a few large values, least squares on log(y + 0.5) starts far
    below its mean, and the first Fisher step overshoots by as much.
    With B_init, the same choice is made against it: a warm start far in a link's saturated
    tail (as when lrt() projects a separated full fit) can be worse than the default, and
    Newton steps from there can stall on the flat part. Rows of B_init with any NaN use the
    default start. Also returns which features took a start other than least squares (the
    flat one or B_init); use_flat=False leaves the flat start out.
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

    other = xp.zeros(Y.shape[1], dtype=bool)
    flat = family.flat_eta(Y, offset) if use_flat else None
    if flat is not None:
        u, _ = least_squares(X, xp.ones((X.shape[0], 1)), xp)  # coefficients of a constant
        B, mu, dev, other = keep_lower(B, mu, dev, flat[:, None] * u, xp.ones(Y.shape[1], dtype=bool))
    if B_init is not None:
        rows = xp.isfinite(B_init).all(axis=1)
        B, mu, dev, better = keep_lower(B, mu, dev, xp.where(rows[:, None], B_init, B), rows)
        other = other | better
    return B, mu, dev, other


def converged(dev_new, dev_old, pred, tol, xp):
    """R's rule |dev - dev_old| / (|dev| + 0.1) < tol, and the Newton step's predicted decrease
    pred = score . step = s^T H^-1 s small as well. Near an optimum the quadratic model holds
    and the two agree; where the deviance stops moving while the score does not (a step cut
    down by halving or by the cap), only the first holds and the fit carries on.
    pred must be finite and non-negative: an information matrix made indefinite by rounding
    gives pred < 0, which says nothing about being near an optimum. Both deviances must be
    finite: inf - inf is NaN, but a NaN deviance must not slip through as a small change."""
    scale = xp.abs(dev_new) + 0.1
    finite = xp.isfinite(dev_new) & xp.isfinite(dev_old)
    small = (xp.abs(dev_new - dev_old) / scale < tol) & valid_pred(pred, xp) & (pred / scale < _PRED_FACTOR * tol)
    return finite & small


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


# Ridge added to the information for every Newton step, relative to its largest diagonal
# entry; retried at the larger value where the step still predicts no decrease.
_RIDGE = (1e-12, 1e-8)


def newton_step(H, score, xp):
    """Batched Newton steps (H + r I)^-1 score, whether each is finite, and its predicted
    decrease pred = score . step (half the deviance's, which is what converged() compares).

    r is _RIDGE[0] times the largest diagonal entry of H. A well-conditioned H (on the QR
    basis, the usual case) barely notices it, and the fixed point, score = 0, does not move.
    But information singular to rounding (cells deep in a saturated tail, such as a patient
    with no counts whose coefficient runs to -inf, add weights below eps relative to the
    others) would otherwise make the solve fail, give a step with pred < 0, or fill every
    component of the step with rounding from the null direction, so that the identified
    coefficients stop short of their optimum by an amount that depends on the rounding
    (which on the GPU changes with the batch of features). With the ridge, the step along a
    near-null direction is long but finite (cap_step limits it), and the others are accurate.
    Rows whose step still predicts no decrease are solved again at _RIDGE[1]; rows that
    still fail come back as zero with finite False.
    """
    eye = xp.eye(H.shape[-1])[None]
    top = xp.abs(xp.diagonal(H, axis1=1, axis2=2)).max(axis=1)[:, None, None]
    # Floored after scaling: a zero H (all weights underflowed) still gets a normal ridge, and a
    # long but finite step that cap_step limits.
    newton = solve(H + xp.maximum(_RIDGE[0] * top, 1e-300) * eye, score[:, :, None], xp)[:, :, 0]
    bad = ~valid_pred((score * newton).sum(axis=1), xp)
    if bool(bad.any()):
        j = xp.flatnonzero(bad)
        ridge = xp.maximum(_RIDGE[1] * top[j], 1e-300)
        newton[j] = solve(H[j] + ridge * eye, score[j][:, :, None], xp)[:, :, 0]
    finite = xp.isfinite(newton).all(axis=1)
    newton = xp.where(finite[:, None], newton, 0.0)
    return newton, finite, (score * newton).sum(axis=1)


def refit_is_better(dev_new, status_new, dev_old, status_old, tol, xp):
    """Whether a refit replaces the fit it retries: the lower deviance, except that within the
    convergence tolerance of each other a converged fit wins over one that is not."""
    close = xp.abs(dev_new - dev_old) <= tol * (xp.abs(dev_old) + 0.1)
    conv_new = (status_new == CONVERGED) | (status_new == Status.SINGULAR)
    conv_old = (status_old == CONVERGED) | (status_old == Status.SINGULAR)
    return xp.where(close & (conv_new != conv_old), conv_new, dev_new < dev_old)


# Information whose smallest eigenvalue is below this times n_coef times its largest is
# singular to rounding (on the QR basis, a well-posed fit's information is well conditioned).
_SINGULAR_RCOND = 100 * np.finfo(np.float64).eps


def covariance(H, status, xp):
    """(cov, null) per feature from the Fisher information H; status is updated in place,
    CONVERGED -> SINGULAR where H is not numerically positive definite.

    cov = H^-1, or where H is singular its pseudo-inverse, which gives the right variance for
    any combination of coefficients orthogonal to the null space. null holds the eigenvectors
    that span the null space as columns (the other columns are zero); _fit._to_x_basis uses
    them to blank the coefficients the data do not identify. A non-finite H is all null.
    """
    p = H.shape[-1]
    eye = xp.eye(p)[None]
    finite = xp.isfinite(H).all(axis=(1, 2))
    ev, V = xp.linalg.eigh(xp.where(finite[:, None, None], H, eye))
    small = ~finite[:, None] | ~(ev > _SINGULAR_RCOND * p * ev[:, -1:])
    singular = small.any(axis=1)
    inv_ev = xp.where(small, 0.0, 1.0 / xp.where(small, 1.0, ev))
    pinv = (V * inv_ev[:, None, :]) @ xp.swapaxes(V, 1, 2)
    cov = xp.where(singular[:, None, None], pinv, inv(xp.where(singular[:, None, None], eye, H), xp))
    status[singular & (status == CONVERGED)] = Status.SINGULAR
    return cov, V * small[:, None, :]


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
    at_opt = finite & ~ok & xp.isfinite(dev_old) & valid_pred(pred, xp) & (pred / scale < tol)
    conv = (accept & converged(dev_new, dev_old, pred, tol, xp)) | at_opt
    micro = accept & ~conv & (frac < _MICRO_STEP) & ((dev_old - dev_new) / scale < tol)
    stalled = (~accept & ~at_opt) | micro
    return accept, conv, stalled


def fit_irls_block(
    Y, X, X_outer, offset, family, *, tol, max_iter, max_halving, xp, B_init=None, diverge=True, use_flat=True
):
    """Fisher scoring for a non-Gaussian family (see _families) on one block of features.

    Returns the per-feature results and, under "mu", the (n_obs, G) fitted means.
    B_init warm-starts the coefficients (see initial_coef). diverge: whether the design lets
    an all-zero (all-one) response send eta to -inf (+inf); see _backend.can_diverge.
    use_flat: whether initial_coef may take the family's flat start.
    """
    n, p = X.shape
    G = Y.shape[1]
    all_zero = (Y > 0).sum(axis=0) == 0
    # Binomial only: every y is 1, the mirror image of all-zero.
    all_one = (Y == 1).all(axis=0) if family.bounded else xp.zeros(G, dtype=bool)
    if not diverge:
        all_zero = all_one = xp.zeros(G, dtype=bool)
    degenerate = all_zero | all_one

    B, mu, dev, warm = initial_coef(Y, X, offset, family, xp, B_init, use_flat)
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
        newton, finite, pred = newton_step(H, score, xp)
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

    # A warm or flat start can still lead onto a flat stretch of the likelihood (a
    # misclassified cell in a saturated tail) where the fit stalls. Refit those features from
    # the least-squares start and keep the better fit (keep_better).
    retry = xp.flatnonzero(warm & ((status == STALLED) | (status == MAX_ITER)))
    if retry.size:
        r = fit_irls_block(
            Y[:, retry], X, X_outer, _offset_cols(offset, retry), family.take(retry),
            tol=tol, max_iter=max_iter, max_halving=max_halving, xp=xp, diverge=diverge, use_flat=False,
        )  # fmt: skip
        better = refit_is_better(r["deviance"], r["status"], dev[retry], status[retry], tol, xp)
        k = retry[better]
        B[k], dev[k], status[k] = r["coef"][better], r["deviance"][better], r["status"][better]
        mu[:, k] = r["mu"][:, better]
        n_iter[retry] += r["n_iter"]

    # Covariance at the final fit: the inverse Fisher information (scale 1). Degenerate
    # features (coefficients unused, possibly NaN) get eta = offset, so that nothing warns.
    eta = X @ xp.where(degenerate[:, None], 0.0, B).T + offset
    w, _ = family.weights_and_resid(Y, eta, mu)
    H = _batched_xtwx(X_outer, w, p)
    H = xp.where(degenerate[:, None, None], xp.eye(p)[None], H)
    cov, null = covariance(H, status, xp)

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
        "null": null,
        "mu": mu,
    }
