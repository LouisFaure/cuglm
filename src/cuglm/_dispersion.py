"""NB overdispersion estimation, batched over features, with the means held fixed.

For each feature, alpha maximises the NB log-likelihood given mu, optionally plus the
Cox-Reid adjustment  -c/2 * log det(X^T W X),  W = mu / (1 + alpha mu).  This is the
estimator of glmGamPoi (c = 0.99), DESeq2 and edgeR (c = 1) at fixed mu. The search is on
u = log(alpha) with Newton steps, safeguarded by a bracket on the sign of the score.

The score and its derivative are written so that no term cancels as alpha -> 0, where the
textbook form subtracts digamma(y + 1/alpha) - digamma(1/alpha) from numbers of size ~y.
Per observation, with x = alpha mu and r = 1/alpha:

    d loglik / d u  =  mu g(x)  -  y x / (1 + x)  +  D(y, alpha)
    g(x)            =  [log1p(x) - x / (1 + x)] / x
    D(y, alpha)     =  y - r [digamma(y + r) - digamma(r)]  =  sum_{k<y} k alpha / (1 + k alpha)

Each of the three terms is O(alpha) as alpha -> 0, and their sum tends to
alpha/2 [(y - mu)^2 - y], the classical score test for overdispersion.
"""

from __future__ import annotations

import math

from ._backend import special
from ._result import Status

ALPHA_MIN = 1e-8  # below this, "no overdispersion" (glmGamPoi's far-left test point)
ALPHA_MAX = 1e16  # upper bound of the search, as in glmGamPoi
_U_LO = math.log(ALPHA_MIN)
_U_HI = math.log(ALPHA_MAX)

_X_SERIES = 1e-3  # x = alpha mu below this: series for g(x)
_Z_SERIES = 1e-2  # alpha y below this: series for D(y, alpha)


def moment_dispersion(Y, xim, xp):
    """glmGamPoi's starting value: (var(y) - xim * mean(y)) / mean(y)^2, clamped at 0.

    xim = 1 / mean(exp(offset)) over all observations and features.
    """
    m = Y.mean(axis=0)
    v = Y.var(axis=0, ddof=1)
    with_mean = m > 0
    est = (v - xim * m) / xp.where(with_mean, m * m, 1.0)
    return xp.where(with_mean & (est > 0), est, 0.0)


def _g_terms(x, xp):
    """g(x) and x g'(x), with series below _X_SERIES."""
    small = x < _X_SERIES
    xs = xp.where(small, 1.0, x)  # keep the direct branch away from x = 0
    h = xp.log1p(xs) - xs / (1.0 + xs)
    g_direct = h / xs
    xg1_direct = xs / (1.0 + xs) ** 2 - g_direct
    g_series = x * (0.5 + x * (-2.0 / 3.0 + x * (0.75 - 0.8 * x)))
    xg1_series = x * (0.5 + x * (-4.0 / 3.0 + x * (2.25 - 3.2 * x)))
    return xp.where(small, g_series, g_direct), xp.where(small, xg1_series, xg1_direct)


def _power_sums(y):
    """P_j = sum_{k=0}^{y-1} k^j for j = 1..6 (Faulhaber), as polynomials in m = y - 1."""
    m = y - 1.0
    m1 = m * (m + 1.0)
    p1 = m1 / 2.0
    p2 = m1 * (2.0 * m + 1.0) / 6.0
    p3 = p1 * p1
    p4 = p2 * (3.0 * m * m + 3.0 * m - 1.0) / 5.0
    p5 = m1 * m1 * (2.0 * m * m + 2.0 * m - 1.0) / 12.0
    p6 = p2 * (3.0 * m**4 + 6.0 * m**3 - 3.0 * m + 1.0) / 7.0
    return p1, p2, p3, p4, p5, p6


def _d_terms(y, alpha, xp):
    """D(y, alpha) and alpha dD/dalpha.

    Below _Z_SERIES = alpha y, D = sum_j (-1)^(j+1) alpha^j P_j(y), truncated after six terms
    (relative error below (alpha y)^6); above it, the digamma form.
    """
    sc = special(xp)
    z = alpha * y
    small = z < _Z_SERIES
    a = alpha
    d_series = xp.zeros_like(z)
    ad1_series = xp.zeros_like(z)
    a_pow = a
    for j, p in enumerate(_power_sums(y), start=1):
        term = a_pow * p * (1.0 if j % 2 else -1.0)
        d_series = d_series + term
        ad1_series = ad1_series + j * term
        a_pow = a_pow * a

    r = 1.0 / xp.where(small, 1.0, alpha)  # the direct branch only sees alpha * y >= 1e-2
    yd = xp.where(small, 1.0, y)
    dpsi = sc.digamma(yd + r) - sc.digamma(r)
    dpsi1 = sc.zeta(2.0, yd + r) - sc.zeta(2.0, r)  # trigamma difference
    d_direct = yd - r * dpsi
    ad1_direct = r * dpsi + r * r * dpsi1
    return xp.where(small, d_series, d_direct), xp.where(small, ad1_series, ad1_direct)


def score_and_hessian(Y, mu, alpha, X, X_outer, cr_factor, xp):
    """d loglik / d log(alpha) and its derivative, per feature. alpha has shape (G,)."""
    n, p = X.shape
    a = alpha[None, :]
    x = a * mu
    g, xg1 = _g_terms(x, xp)
    d, ad1 = _d_terms(Y, a, xp)
    score = (mu * g - Y * x / (1.0 + x) + d).sum(axis=0)
    hess = (mu * xg1 - Y * x / (1.0 + x) ** 2 + ad1).sum(axis=0)
    if cr_factor:
        w = mu / (1.0 + x)
        w2 = w * w
        B = (X_outer.T @ w).T.reshape(-1, p, p)
        M = (X_outer.T @ w2).T.reshape(-1, p, p)
        N = (X_outer.T @ (w2 * w)).T.reshape(-1, p, p)
        BiM = xp.linalg.solve(B, M)
        BiN = xp.linalg.solve(B, N)
        T = xp.trace(BiM, axis1=1, axis2=2)
        T2 = xp.einsum("gij,gji->g", BiM, BiM)
        TN = xp.trace(BiN, axis1=1, axis2=2)
        score = score + 0.5 * cr_factor * alpha * T
        hess = hess + 0.5 * cr_factor * (alpha * T + alpha * alpha * (T2 - 2.0 * TN))
    return score, hess


def estimate_dispersion_block(Y, mu, X, X_outer, *, cr_factor, tol, max_iter, xp):
    """alpha per feature (G,) at fixed mu, plus iteration counts and Status codes."""
    G = Y.shape[1]
    alpha = xp.zeros(G)
    n_iter = xp.zeros(G, dtype=xp.int32)
    status = xp.full(G, Status.MAX_ITER, dtype=xp.int8)

    all_zero = (Y > 0).sum(axis=0) == 0
    s_left, _ = score_and_hessian(Y, mu, xp.full(G, ALPHA_MIN), X, X_outer, cr_factor, xp)
    no_od = ~all_zero & ~(s_left > 0)
    status[all_zero] = Status.ALL_ZERO
    status[no_od] = Status.ALPHA_ZERO
    todo = ~(all_zero | no_od)

    # Start from the moment estimate of the raw counts, as glmGamPoi's optimiser does.
    m = Y.mean(axis=0)
    start = (Y.var(axis=0, ddof=1) - m) / xp.where(m > 0, m * m, 1.0)
    start = xp.where((start > 0) & xp.isfinite(start), start, 0.5)
    u = xp.clip(xp.log(start), _U_LO, _U_HI)
    lo = xp.full(G, _U_LO)
    hi = xp.full(G, _U_HI)
    done = ~todo

    for _ in range(max_iter):
        idx = xp.flatnonzero(~done)
        if idx.size == 0:
            break
        ua, loa, hia = u[idx], lo[idx], hi[idx]
        s, h = score_and_hessian(Y[:, idx], mu[:, idx], xp.exp(ua), X, X_outer, cr_factor, xp)
        up = s > 0
        loa = xp.where(up, ua, loa)
        hia = xp.where(up, hia, ua)
        newton = ua - s / h
        ok = (h < 0) & xp.isfinite(newton) & (newton > loa) & (newton < hia)
        # Fallback: walk one unit of log(alpha) toward the root while one side of the bracket
        # is still the search bound, then bisect.
        walk = xp.where(up, xp.minimum(ua + 1.0, 0.5 * (ua + hia)), xp.maximum(ua - 1.0, 0.5 * (ua + loa)))
        open_side = xp.where(up, hia == _U_HI, loa == _U_LO)
        fallback = xp.where(open_side, walk, 0.5 * (loa + hia))
        root = s == 0  # an exact root: stay (the bracket test would reject this Newton target)
        u_new = xp.where(root, ua, xp.where(ok, newton, fallback))

        conv = root | (xp.abs(u_new - ua) < tol) | (hia - loa < tol)
        u[idx] = u_new
        lo[idx] = loa
        hi[idx] = hia
        n_iter[idx] += 1
        status[idx[conv]] = Status.CONVERGED
        done[idx[conv]] = True

    alpha = xp.where(todo, xp.exp(u), 0.0)
    return alpha, n_iter, status
