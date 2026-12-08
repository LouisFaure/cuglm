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

from ._backend import solve, special
from ._families import nb_loglik, power_sums
from ._result import Status
from ._solvers import _batched_xtwx

ALPHA_MIN = 1e-8  # below this, "no overdispersion" (glmGamPoi's far-left test point)
ALPHA_MAX = 1e16  # upper bound of the search, as in glmGamPoi
_U_LO = math.log(ALPHA_MIN)
_U_HI = math.log(ALPHA_MAX)

_X_SERIES = 1e-3  # x = alpha mu below this: series for g(x)
_NULL_RCOND = 1e-7  # Cox-Reid: directions of X^T diag(mu) X below this relative eigenvalue are dropped (_cr_basis)
_Z_SERIES = 1e-2  # alpha y below this: series for D(y, alpha)


def moment_dispersion(Y, xim, xp):
    """glmGamPoi's starting value: (var(y) - xim * mean(y)) / mean(y)^2, clamped at 0.

    xim = 1 / mean(exp(offset)) over the observations, per feature (or one value for all).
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


def _d_terms(y, alpha, xp):
    """D(y, alpha) and alpha dD/dalpha.

    Below _Z_SERIES = alpha max(y, 1), D = sum_j (-1)^(j+1) alpha^j P_j(y), truncated after six terms
    (relative error below (alpha y)^6); above it, the digamma form.
    """
    sc = special(xp)
    # The series is in powers of alpha with coefficients P_j(y); alpha y < 1e-2 bounds its terms
    # only for y >= 1 (y = 0 and y = 1 give P_j = 0). max(y, 1) also covers fractional counts.
    z = alpha * xp.maximum(y, 1.0)
    small = z < _Z_SERIES
    a = alpha
    d_series = xp.zeros_like(z)
    ad1_series = xp.zeros_like(z)
    a_pow = a
    for j, p in enumerate(power_sums(y), start=1):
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


def _slice_basis(basis, idx):
    """Subset a cached ``_cr_basis`` tuple along the feature axis (or return None)."""
    if basis is None:
        return None
    V, keep, ok, full = basis
    return V[idx], keep[idx], ok[idx], full[idx]


def score_and_hessian(Y, mu, alpha, X, X_outer, cr_factor, xp, *, basis=None):
    """d loglik / d log(alpha) and its derivative, per feature. alpha has shape (G,).

    If ``basis`` is provided, it must be the ``_cr_basis(X_outer, mu, p, xp)`` tuple aligned
    with the columns of ``mu``.
    """
    p = X.shape[1]
    G = Y.shape[1]
    a = alpha[None, :]
    x = a * mu
    g, xg1 = _g_terms(x, xp)
    d, ad1 = _d_terms(Y, a, xp)
    score = (mu * g - Y * x / (1.0 + x) + d).sum(axis=0)
    hess = (mu * xg1 - Y * x / (1.0 + x) ** 2 + ad1).sum(axis=0)
    if cr_factor:
        w = mu / (1.0 + x)
        # Fill [w, w^2, w^3] directly into one (n, 3G) buffer to avoid extra (n, G) temporaries.
        W = xp.empty((Y.shape[0], 3 * G), dtype=w.dtype)
        W[:, :G] = w
        W[:, G : 2 * G] = w * w
        W[:, 2 * G :] = W[:, G : 2 * G] * w
        BMN = _batched_xtwx(X_outer, W, p)
        B, M, N = BMN[:G], BMN[G : 2 * G], BMN[2 * G :]
        V, keep, ok, full = _cr_basis(X_outer, mu, p, xp) if basis is None else basis
        # When all directions are kept (orthogonal V), trace invariants hold directly on B, M, N
        # without 6 batched (G, p, p) V^T A V multiplications.
        if not bool(full.all()):
            sub = xp.flatnonzero(~full)
            V_sub, keep_sub, ok_sub = V[sub], keep[sub], ok[sub, None, None]
            B[sub] = _restrict(xp.where(ok_sub, B[sub], 0.0), V_sub, keep_sub, 1.0, xp)
            M[sub] = _restrict(xp.where(ok_sub, M[sub], 0.0), V_sub, keep_sub, 0.0, xp)
            N[sub] = _restrict(xp.where(ok_sub, N[sub], 0.0), V_sub, keep_sub, 0.0, xp)
        BiM = solve(B, M, xp)
        BiN = solve(B, N, xp)
        T = xp.trace(BiM, axis1=1, axis2=2)
        T2 = xp.einsum("gij,gji->g", BiM, BiM)
        TN = xp.trace(BiN, axis1=1, axis2=2)
        T = xp.where(ok, T, xp.nan)
        score = score + 0.5 * cr_factor * alpha * T
        hess = hess + 0.5 * cr_factor * (alpha * T + alpha * alpha * (T2 - 2.0 * TN))
    return score, hess


def _cr_basis(X_outer, mu, p, xp):
    """The directions the Cox-Reid term is taken on, per feature: (V, keep, ok, full).

    A coefficient that runs to -inf (a patient with no counts) leaves cells with weights ~0,
    and X^T W X singular to rounding. There, its inverse and log det are rounding noise, and
    the Cox-Reid term, hence alpha, came out different for the same feature in another batch
    (or on the CPU and the GPU). The term is taken on the eigenvectors V of
    B0 = X^T diag(mu) X whose eigenvalue is above _NULL_RCOND times the largest (keep); in the
    limit of the diverging coefficient, that is the term of the model without those cells
    and that coefficient. A kept direction carries rounding of about eps / _NULL_RCOND
    relative to the term.

    B0 does not depend on alpha (cells with weights ~0 have alpha mu ~0, so W = mu there), and
    neither do these directions. The adjusted likelihood (objective) and its derivatives
    (score_and_hessian) are therefore those of one function of alpha at fixed mu, continuous,
    with no direction switching in or out as alpha moves.

    ok is False where B0 is not finite or has no positive eigenvalue; the term is then NaN or
    -inf, and the caller marks the feature STALLED. full is True where ok holds and every
    direction is kept, allowing callers to skip the orthogonal V^T A V similarity transforms.
    """
    B0 = _batched_xtwx(X_outer, mu, p)
    finite = xp.isfinite(B0).all(axis=(1, 2))
    lam, V = xp.linalg.eigh(xp.where(finite[:, None, None], B0, xp.eye(p)[None]))
    ok = finite & (lam[:, -1] > 0)
    keep = ok[:, None] & (lam > _NULL_RCOND * lam[:, -1:]) & (lam > 0)
    full = ok & keep.all(axis=1)
    return V, keep, ok, full


def _restrict(A, V, keep, fill, xp):
    """V^T A V with the rows and columns of dropped directions replaced by fill * identity:
    block diagonal, the kept block of V^T A V and a fill * I block for the others."""
    Av = xp.swapaxes(V, 1, 2) @ A @ V
    both = keep[:, :, None] & keep[:, None, :]
    return xp.where(both, Av, fill * xp.eye(A.shape[-1])[None])


def objective(Y, mu, alpha, X_outer, p, cr_factor, xp, *, basis=None):
    """NB log-likelihood at fixed mu, minus cr_factor / 2 * log det(X^T W X); alpha may be 0.

    log det is that of X^T W X on the directions of _cr_basis (pass ``basis`` aligned with
    the columns of ``mu`` to reuse a cached basis). A singular or non-finite X^T W X there
    gives -inf, so that point never wins a comparison.
    """
    ll = nb_loglik(Y, mu, alpha, xp)
    if cr_factor:
        w = mu / (1.0 + alpha[None, :] * mu)
        B = _batched_xtwx(X_outer, w, p)
        V, keep, ok, full = _cr_basis(X_outer, mu, p, xp) if basis is None else basis
        if not bool(full.all()):
            sub = xp.flatnonzero(~full)
            B[sub] = _restrict(xp.where(ok[sub, None, None], B[sub], 0.0), V[sub], keep[sub], 1.0, xp)
        sign, logdet = xp.linalg.slogdet(B)
        ll = xp.where(ok & (sign > 0), ll - 0.5 * cr_factor * logdet, -xp.inf)
    return ll


# "mle": where the score at ALPHA_MIN is negative, the best point of this grid of log(alpha)
# (four per decade) is refined by the search and then compared with alpha = 0, to catch an
# interior maximum beyond a dip.
_GRID = tuple(math.log(10.0) * k / 4 for k in range(-24, 33))
# Relative margin by which the joint fit at alpha > 0 must beat the Poisson fit to be kept
# (_fit._estimate); within it, alpha = 0.
_TIE = 1e-10
# Relative margin by which a grid point must rise above a neighbour to count as a peak: the
# likelihood is flat to rounding as alpha -> 0.
_NOISE = 1e-12


def estimate_dispersion_block(Y, mu, X, X_outer, *, cr_factor, tol, max_iter, xp, global_check=False):
    """alpha per feature (G,) at fixed mu, plus iteration counts and Status codes.

    As glmGamPoi: alpha = 0 (ALPHA_ZERO) when the score at ALPHA_MIN is not positive, else a
    safeguarded Newton search on log(alpha) from the moment estimate. global_check ("mle")
    replaces the score test by a search from the best interior local maximum of the likelihood
    on a grid, since a negative score near 0 only shows a local maximum there; the caller
    then compares the joint fit with the Poisson one.

    If the Cox-Reid adjusted likelihood keeps increasing up to ALPHA_MAX, or cannot be
    evaluated (non-finite X^T W X), alpha is estimated without the adjustment (NO_COX_REID),
    glmGamPoi's last fallback. A singular X^T W X is not a reason: the adjustment is taken on
    its identified directions (_cr_basis). Without the adjustment, a search that still ends
    at ALPHA_MAX reports ALPHA_MAX, and one with no finite score STALLED.
    """
    G = Y.shape[1]
    p = X.shape[1]
    status = xp.full(G, Status.MAX_ITER, dtype=xp.int8)
    all_zero = (Y > 0).sum(axis=0) == 0
    basis = _cr_basis(X_outer, mu, p, xp) if cr_factor else None
    s_left, _ = score_and_hessian(Y, mu, xp.full(G, ALPHA_MIN), X, X_outer, cr_factor, xp, basis=basis)
    bad = ~all_zero & ~xp.isfinite(s_left)
    no_od = ~all_zero & ~bad & ~(s_left > 0)

    # Start from the moment estimate of the raw counts, as glmGamPoi's optimiser does.
    m = Y.mean(axis=0)
    start = (Y.var(axis=0, ddof=1) - m) / xp.where(m > 0, m * m, 1.0)
    start = xp.where((start > 0) & xp.isfinite(start), start, 0.5)
    u = xp.clip(xp.log(start), _U_LO, _U_HI)
    lo = xp.full(G, _U_LO)
    hi = xp.full(G, _U_HI)

    jj = xp.zeros(0, dtype=xp.int64)  # features searched from a grid peak
    if global_check and bool(no_od.any()):
        j = xp.flatnonzero(no_od)
        Yj, muj = Y[:, j], mu[:, j]
        basis_j = _slice_basis(basis, j)
        grid = xp.asarray(_GRID)
        obj = xp.stack(
            [objective(Yj, muj, xp.full(j.size, math.exp(g)), X_outer, p, cr_factor, xp, basis=basis_j) for g in _GRID]
        )
        # The best local maximum of the grid away from its first point (1e-6, where the
        # likelihood is that at alpha = 0) is refined, whether or not it beats alpha = 0 at
        # these means: once the coefficients are refitted at that alpha, the joint likelihood
        # may well beat the Poisson fit. The caller compares the two joint fits at the end
        # (_fit._estimate). No such maximum: the likelihood falls from alpha = 0, alpha stays 0.
        left = xp.concatenate([xp.full((1, j.size), xp.inf), obj[:-1]])
        right = xp.concatenate([obj[1:], xp.full((1, j.size), -xp.inf)])
        rise = obj - xp.minimum(left, right)
        peak = (obj >= left) & (obj >= right) & xp.isfinite(obj) & (rise > _NOISE * (xp.abs(obj) + 1.0))
        peak[0] = False
        k = xp.argmax(xp.where(peak, obj, -xp.inf), axis=0)
        has = peak.any(axis=0)
        jj, kk = j[has], k[has]
        no_od[jj] = False
        u[jj] = grid[kk]
        lo[jj] = xp.where(kk > 0, grid[xp.maximum(kk - 1, 0)], _U_LO)
        hi[jj] = xp.where(kk < len(_GRID) - 1, grid[xp.minimum(kk + 1, len(_GRID) - 1)], _U_HI)
        grid_lo, grid_hi = lo[jj].copy(), hi[jj].copy()

    status[all_zero] = Status.ALL_ZERO
    status[no_od] = Status.ALPHA_ZERO
    status[bad] = Status.STALLED
    todo = ~(all_zero | no_od | bad)
    n_iter = _search(Y, mu, u, lo, hi, todo, status, X, X_outer, cr_factor, tol, max_iter, xp, basis=basis)
    alpha = xp.where(todo, xp.exp(u), 0.0)

    if jj.size:
        # A grid peak whose search ends on the edge of its bracket, with the score still
        # pointing out of it, was no maximum of the likelihood (rounding on the grid): alpha = 0.
        at_lo = u[jj] - grid_lo < tol
        at_hi = (grid_hi - u[jj] < tol) & (grid_hi < _U_HI)
        edge = (at_lo | at_hi) & (status[jj] == Status.CONVERGED)
        if bool(edge.any()):
            e = jj[edge]
            s_e, _ = score_and_hessian(
                Y[:, e], mu[:, e], alpha[e], X, X_outer, cr_factor, xp, basis=_slice_basis(basis, e)
            )
            out = xp.where(at_lo[edge], s_e < 0, s_e > 0)
            alpha[e[out]] = 0.0
            status[e[out]] = Status.ALPHA_ZERO
            todo[e[out]] = False

    at_max = todo & (u > _U_HI - 1e-3)
    # With the adjustment, a search that ran to ALPHA_MAX or stalled (no finite score) is
    # redone without it.
    redo = (at_max | (status == Status.STALLED)) if cr_factor else at_max
    if bool(redo.any()):
        j = xp.flatnonzero(redo)
        if cr_factor:
            a2, it2, st2 = estimate_dispersion_block(
                Y[:, j], mu[:, j], X, X_outer, cr_factor=0.0, tol=tol, max_iter=max_iter, xp=xp,
                global_check=global_check,
            )  # fmt: skip
            alpha[j] = a2
            n_iter[j] += it2
            # Converged or at alpha = 0, the estimate is the unadjusted one: say so.
            fell_back = (st2 == Status.CONVERGED) | (st2 == Status.ALPHA_ZERO)
            status[j] = xp.where(fell_back, Status.NO_COX_REID, st2)
        else:
            status[j] = Status.ALPHA_MAX
    return alpha, n_iter, status


def _search(Y, mu, u, lo, hi, todo, status, X, X_outer, cr_factor, tol, max_iter, xp, *, basis=None):
    """Safeguarded Newton on log(alpha) for the features in todo; updates u and status in place."""
    n_iter = xp.zeros(Y.shape[1], dtype=xp.int32)
    done = ~todo
    for _ in range(max_iter):
        idx = xp.flatnonzero(~done)
        if idx.size == 0:
            break
        ua, loa, hia = u[idx], lo[idx], hi[idx]
        s, h = score_and_hessian(
            Y[:, idx], mu[:, idx], xp.exp(ua), X, X_outer, cr_factor, xp, basis=_slice_basis(basis, idx)
        )
        # No score (a non-finite Cox-Reid matrix): stop where it is, STALLED.
        bad = ~xp.isfinite(s)
        s = xp.where(bad, 0.0, s)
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
        conv = conv & ~bad
        status[idx[conv]] = Status.CONVERGED
        status[idx[bad]] = Status.STALLED
        done[idx[conv | bad]] = True
    return n_iter
