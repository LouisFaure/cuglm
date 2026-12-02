"""cuglm.fit: validate inputs, stream feature blocks through a solver, gather results."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.special import logsumexp

from ._backend import (
    FeatureMatrix,
    asarray,
    can_diverge,
    default_batch_size,
    feature_blocks,
    get_xp,
    is_sparse,
    to_numpy,
)
from ._dispersion import _TIE, estimate_dispersion_block, moment_dispersion, objective
from ._families import FAMILIES, LINKS, Binomial, NegativeBinomial
from ._result import GLMResult, Status
from ._solvers import fit_gaussian_block, fit_irls_block
from ._sparse_binomial import MAX_COEF, as_binary_csc, fit_binomial_sparse


def fit(
    Y,
    X,
    *,
    family: str = "nb",
    link: str | None = None,
    dispersion=None,
    cox_reid: bool | None = None,
    offset=None,
    size_factors=None,
    device: str = "gpu",
    tol: float = 1e-8,
    max_iter: int = 100,
    max_halving: int = 30,
    batch_size: int | None = None,
    coef_init=None,
) -> GLMResult:
    """Fit one GLM per feature (column of Y), all sharing the design X.

    Parameters
    ----------
    Y
        (n_obs, n_features) response: NumPy, CuPy, or a SciPy/CuPy sparse matrix. Counts for
        "poisson" and "nb".
    X
        (n_obs, n_coef) design matrix of full column rank. Include the intercept column yourself.
    family
        "gaussian" (identity link), "poisson" or "nb" (log link), or "binomial" for a 0/1
        response such as binarized peak counts.
    link
        "binomial" only: "logit" (default) or "cloglog". With cloglog,
        P(y = 1) = 1 - exp(-exp(eta)), the probability that a Poisson count with log-mean eta is
        positive, so size factors act on the count scale exactly as for "poisson".
    dispersion
        "nb" only. The overdispersion alpha (Var = mu + alpha mu^2; MASS's theta is 1 / alpha),
        either fixed, as a scalar or one value per feature (alpha = 0 is Poisson), or estimated
        per feature:

        - "glmgampoi": glmGamPoi's estimate (glm_gp with overdispersion_shrinkage = FALSE). Fit
          the coefficients at a moment estimate of alpha, maximise the Cox-Reid adjusted
          likelihood of alpha at those means (adjustment scaled by 0.99), then refit the
          coefficients at that alpha.
        - "mle": the joint maximum likelihood estimate of alpha and the coefficients, as
          MASS::glm.nb, found by alternating the two steps until alpha converges. No Cox-Reid
          adjustment by default.
    cox_reid
        With an estimated dispersion, whether to add the Cox-Reid adjustment. None uses the
        method's default (True for "glmgampoi", False for "mle").
    offset
        Scalar, (n_obs,) or (n_obs, n_features), added to the linear predictor.
    size_factors
        (n_obs,) positive; log(size_factors) is added to the offset.
    device
        "gpu" (CuPy) or "cpu" (NumPy, same algorithm, for reference and debugging).
    tol, max_iter, max_halving
        Fisher scoring stops when |dev - dev_old| / (|dev| + 0.1) < tol, the criterion of R's
        glm and of glmGamPoi, and the step's predicted decrease in deviance is below 10 tol as
        well. A step that raises the deviance is halved, up to max_halving times, until it
        lowers it; if none does, the feature is STALLED (or CONVERGED, if the full step
        predicted a decrease below tol).
    batch_size
        Features per block. By default, enough to use about a quarter of free GPU memory.
    coef_init
        (n_features, n_coef) starting coefficients, for instance from a related fit; rows with
        NaN use the default start. It changes the number of iterations, not the converged fit.
        GLMResult.lrt uses it to start the reduced fit from the full one.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    if link is not None and family not in LINKS:
        raise ValueError(f"link only applies to {tuple(LINKS)}")
    if family == "binomial" and link is None:
        link = "logit"
    xp = get_xp(device)
    if not 0 < tol < np.inf:
        raise ValueError("tol must be positive and finite")
    if max_iter < 0 or max_halving < 0:
        raise ValueError("max_iter and max_halving must be >= 0")
    if batch_size is not None and (not isinstance(batch_size, int | np.integer) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer")
    opts = {"device": device, "tol": tol, "max_iter": max_iter, "max_halving": max_halving, "batch_size": batch_size}
    if len(getattr(Y, "shape", ())) != 2:
        raise ValueError(f"Y must be 2-D (observations x features), got shape {getattr(Y, 'shape', None)}")
    n_obs, n_features = Y.shape

    X_host = np.asarray(to_numpy(X), dtype=np.float64)
    if X_host.ndim != 2 or X_host.shape[0] != n_obs:
        raise ValueError(f"X must be (n_obs={n_obs}, n_coef), got shape {X_host.shape}")
    if not np.isfinite(X_host).all():
        raise ValueError("X has non-finite values")
    n_coef = X_host.shape[1]
    if n_coef == 0:
        raise ValueError("X needs at least one column")
    if np.linalg.matrix_rank(X_host) < n_coef:
        raise ValueError("X is not of full column rank, or too ill-conditioned to tell")
    if n_obs <= n_coef:
        raise ValueError(f"need more observations ({n_obs}) than coefficients ({n_coef})")

    # Every fit runs on Q of X = QR (orthonormal columns), and coefficients are mapped back at
    # the end: beta = R^-1 beta_Q, cov = R^-1 cov_Q R^-T. Fisher scoring is invariant to the
    # change of basis, but X^T W X is then as well conditioned as W allows, whatever the
    # scaling, centring or near-collinearity of the columns of X, and the step cap's bound on
    # max |Q step| (_solvers.cap_step) is tight.
    Q_host, R_host = np.linalg.qr(X_host)
    R_inv = np.linalg.inv(R_host)

    offset_host = _offset(offset, size_factors, n_obs, n_features)
    if coef_init is not None:
        coef_init = np.asarray(to_numpy(coef_init), dtype=np.float64)
        if coef_init.shape != (n_features, n_coef):
            raise ValueError(f"coef_init must be (n_features, n_coef) = {(n_features, n_coef)}, got {coef_init.shape}")
        coef_init = coef_init @ R_host.T  # in the Q basis
    alpha_host, method = _dispersion(family, dispersion, n_features)
    if method is None and cox_reid is not None:
        raise ValueError("cox_reid only applies when the dispersion is estimated")
    if cox_reid is None:
        cox_reid = method == "glmgampoi"
    cr_factor = (GLMGAMPOI_CR_FACTOR if method == "glmgampoi" else 1.0) if cox_reid else 0.0
    if method is not None:
        alpha_host = np.empty(n_features)
        # Per feature: 1 / mean(exp(offset)), through log-sum-exp so that no exp overflows.
        # "mle" centres the offsets first, so that its starting alpha (moment_dispersion) does
        # not depend on the scale of the size factors, which the intercept absorbs; started
        # at alpha = 0, the alternation can miss a maximum that the Poisson means hide.
        off_m = offset_host - offset_host.mean(axis=0) if method == "mle" else offset_host
        log_mean = logsumexp(off_m, axis=0) - np.log(n_obs)
        xim = np.exp(-np.clip(log_mean, -700.0, 700.0))
    # Whether an all-zero (all-one) feature has its MLE at infinity; else it is fitted.
    diverge = family != "gaussian" and can_diverge(X_host)

    # Sparse 0/1 input on the GPU: a fused kernel that never densifies Y.
    if family == "binomial" and xp is not np and is_sparse(Y):
        if offset_host.shape[1] == 1 and n_coef <= MAX_COEF:
            indptr, indices = as_binary_csc(Y)
            res = fit_binomial_sparse(
                indptr, indices, n_obs, Q_host, offset_host[:, 0], link,
                tol=tol, max_iter=max_iter, max_halving=max_halving, coef_init=coef_init, diverge=diverge,
            )  # fmt: skip
            out = _to_x_basis({key: to_numpy(value) for key, value in res.items()}, R_inv)
            return _result(Y, X_host, family, link, None, offset_host, out, None, opts)
        warnings.warn(
            f"the sparse binomial kernel needs one offset for all features and at most {MAX_COEF} coefficients; "
            "falling back to dense feature blocks, which is much slower on large data",
            stacklevel=2,
        )

    Ym = FeatureMatrix(Y, xp)
    Xd = asarray(Q_host, xp)
    # X^T W X for every feature as one GEMM needs the (n_obs, p^2) outer products; the
    # Gaussian fit does not.
    X_outer = None if family == "gaussian" else (Xd[:, :, None] * Xd[:, None, :]).reshape(n_obs, n_coef * n_coef)
    if batch_size is None:
        batch_size = default_batch_size(n_obs, n_features, xp)

    out = {
        "coef": np.empty((n_features, n_coef)),
        "cov": np.empty((n_features, n_coef, n_coef)),
        "deviance": np.empty(n_features),
        "loglik": np.empty(n_features),
        "scale": np.empty(n_features),
        "n_iter": np.empty(n_features, dtype=np.int32),
        "status": np.empty(n_features, dtype=np.int8),
        "null": np.zeros((n_features, n_coef, n_coef)),  # see _solvers.covariance (Gaussian: none)
    }
    disp_status = np.empty(n_features, dtype=np.int8) if method is not None else None
    for start, stop in feature_blocks(n_features, batch_size):
        Yb = Ym.block(start, stop)
        off_b = asarray(offset_host if offset_host.shape[1] == 1 else offset_host[:, start:stop], xp)
        if not bool(xp.isfinite(Yb).all()):
            raise ValueError("Y has non-finite values")
        if family == "gaussian":
            res = fit_gaussian_block(Yb, Xd, off_b, xp)
        else:
            if family == "binomial":
                if bool(((Yb != 0) & (Yb != 1)).any()):
                    raise ValueError("family='binomial' needs a 0/1 response")
            elif bool((Yb < 0).any()):
                raise ValueError(f"family={family!r} needs non-negative Y")
            fit_opts = {"tol": tol, "max_iter": max_iter, "max_halving": max_halving, "diverge": diverge}
            B_init = None if coef_init is None else asarray(coef_init[start:stop], xp)
            if family == "binomial":
                res = fit_irls_block(Yb, Xd, X_outer, off_b, Binomial(link, xp), xp=xp, B_init=B_init, **fit_opts)
            elif method is None:
                fam = NegativeBinomial(asarray(alpha_host[start:stop], xp), xp)
                res = fit_irls_block(Yb, Xd, X_outer, off_b, fam, xp=xp, B_init=B_init, **fit_opts)
            else:
                xim_b = asarray(xim if xim.size == 1 else xim[start:stop], xp)
                alpha_b, res, dstat = _estimate(Yb, off_b, Xd, X_outer, fit_opts, method, cr_factor, xim_b, B_init, xp)
                alpha_host[start:stop] = to_numpy(alpha_b)
                disp_status[start:stop] = to_numpy(dstat)
            res.pop("mu")
        for key, value in res.items():
            out[key][start:stop] = to_numpy(value)

    return _result(Y, X_host, family, link, alpha_host, offset_host, _to_x_basis(out, R_inv), disp_status, opts)


# A coefficient whose share of a null direction (relative to the direction's largest) is
# above this is not identified by the data.
_NULL_SHARE = 1e-6


def _to_x_basis(out, R_inv):
    """Coefficients and covariances fitted on Q, mapped back to the columns of X.

    For a SINGULAR fit, the null directions of the information (out["null"], on Q) become
    R^-1 null on X; the rows and columns of cov for the coefficients they involve are set to
    NaN, and the rest of cov, from the pseudo-inverse, stays valid.
    """
    out["coef"] = out["coef"] @ R_inv.T
    out["cov"] = R_inv @ out["cov"] @ R_inv.T
    null = out.pop("null", None)
    if null is not None:
        N = np.abs(R_inv @ null)
        share = N / np.maximum(N.max(axis=1, keepdims=True), 1e-300)  # zero columns stay 0
        unidentified = (share > _NULL_SHARE).any(axis=2)
        g, j = np.nonzero(unidentified)
        out["cov"][g, j, :] = np.nan
        out["cov"][g, :, j] = np.nan
    return out


def _result(Y, X, family, link, alpha, offset, out, disp_status, opts):
    """Package the per-feature arrays, with the refit that lrt() uses for a reduced design."""
    dispersion = alpha if family == "nb" else None

    def refit(X_reduced):
        # Same settings, offsets and NB alpha. Start from the full fit's linear predictor
        # projected onto the reduced design, coef @ lstsq(X_reduced, X).T, wherever that start
        # has a lower deviance than the default one (see _solvers.initial_coef).
        X_reduced = np.asarray(to_numpy(X_reduced), dtype=np.float64)
        if X_reduced.ndim != 2 or X_reduced.shape[0] != X.shape[0] or not np.isfinite(X_reduced).all():
            raise ValueError(f"X_reduced must be a finite (n_obs={X.shape[0]}, k) matrix, got shape {X_reduced.shape}")
        if X_reduced.shape[1] >= X.shape[1]:
            raise ValueError("X_reduced must have fewer columns than the full design")
        proj = np.linalg.lstsq(X_reduced, X, rcond=None)[0]
        return fit(
            Y, X_reduced, family=family, link=link, dispersion=dispersion, offset=offset,
            coef_init=out["coef"] @ proj.T, **opts,
        )  # fmt: skip

    return GLMResult(
        family=family,
        link=link,
        dispersion=alpha if family in ("poisson", "nb") else None,
        n_obs=X.shape[0],
        _refit=refit,
        dispersion_status=disp_status,
        **out,
    )


GLMGAMPOI_CR_FACTOR = 0.99  # glmGamPoi scales the Cox-Reid term by 0.99 (src/overdispersion.cpp)
_DISP_TOL = 1e-10  # convergence of log(alpha) in the per-feature Newton search
_DISP_MAX_ITER = 200
_JOINT_TOL = 1e-8  # "mle": stop alternating when log(alpha) moves less than this
_JOINT_MAX_ITER = 100
# "mle": also stop when the joint log-likelihood changes by less than this times tol, relative
# (the likelihood is quadratic in log(alpha) near its maximum, so tol itself stops early).
_JOINT_OBJ_TOL = 1e-6


def _estimate(Yb, off_b, Xd, X_outer, fit_opts, method, cr_factor, xim, B_init, xp):
    """Estimate alpha for one block. Returns (alpha, fit at alpha, dispersion status).

    "glmgampoi": fit at the moment estimate, estimate alpha at those means, refit.
    "mle": keep alternating for the features whose log(alpha) still moves by more than
    _JOINT_TOL and whose joint (adjusted) log-likelihood still changes by more than
    _JOINT_OBJ_TOL times the fit's tol, relative; those still moving after _JOINT_MAX_ITER
    rounds get status MAX_ITER, at the round with the highest joint likelihood. The
    alternation can end at a local maximum; where the Poisson fit (alpha = 0) has the higher
    likelihood (adjusted, unless the estimate is NO_COX_REID), it is returned instead, with
    status ALPHA_ZERO.
    n_iter is the total number of Fisher-scoring iterations over all the fits.
    """
    p = Xd.shape[1]

    def solve(cols, alpha, B_init):
        Y = Yb if cols is None else Yb[:, cols]
        off = off_b if cols is None or off_b.shape[1] == 1 else off_b[:, cols]
        return fit_irls_block(Y, Xd, X_outer, off, NegativeBinomial(alpha, xp), xp=xp, B_init=B_init, **fit_opts)

    def estimate(cols, mu):
        Y = Yb if cols is None else Yb[:, cols]
        return estimate_dispersion_block(
            Y, mu, Xd, X_outer, cr_factor=cr_factor, tol=_DISP_TOL, max_iter=_DISP_MAX_ITER, xp=xp,
            global_check=method == "mle",
        )  # fmt: skip

    def joint(cols, mu, alpha, dstat):
        """Log-likelihood at the fitted means, with the Cox-Reid term unless NO_COX_REID."""
        Y = Yb[:, cols]
        obj = objective(Y, mu, alpha, X_outer, p, cr_factor, xp)
        plain = xp.flatnonzero(dstat == Status.NO_COX_REID) if cr_factor else xp.zeros(0, dtype=xp.int64)
        if plain.size:
            obj[plain] = objective(Y[:, plain], mu[:, plain], alpha[plain], X_outer, p, 0.0, xp)
        return obj

    def put(cols, r):
        for key, value in r.items():
            if key == "mu":
                res["mu"][:, cols] = value
            elif key != "n_iter":
                res[key][cols] = value

    res = solve(None, moment_dispersion(Yb, xim, xp), B_init)
    total = res["n_iter"].copy()
    alpha, _, dstat = estimate(None, res["mu"])
    res = solve(None, alpha, res["coef"])
    total += res["n_iter"]
    if method == "glmgampoi":
        res["n_iter"] = total
        return alpha, res, dstat

    G = Yb.shape[1]
    every = xp.arange(G)
    obj = joint(every, res["mu"], alpha, dstat)
    best = (obj.copy(), alpha.copy(), res["coef"].copy(), dstat.copy())
    active = every
    for _ in range(_JOINT_MAX_ITER - 1):
        a_new, _, d_new = estimate(active, res["mu"][:, active])
        r = solve(active, a_new, res["coef"][active])
        total[active] += r["n_iter"]
        o_new = joint(active, r["mu"], a_new, d_new)
        moved = xp.abs(xp.log(xp.maximum(a_new, 1e-300)) - xp.log(xp.maximum(alpha[active], 1e-300)))
        changed = xp.abs(o_new - obj[active]) / (xp.abs(o_new) + 0.1)
        alpha[active], dstat[active], obj[active] = a_new, d_new, o_new
        put(active, r)
        up = o_new > best[0][active]
        k = active[up]
        best[0][k], best[1][k], best[2][k], best[3][k] = o_new[up], a_new[up], r["coef"][up], d_new[up]
        # o_new is NaN where the fit failed: such features stop moving.
        active = active[(moved > _JOINT_TOL) & (changed >= _JOINT_OBJ_TOL * fit_opts["tol"])]
        if active.size == 0:
            break
    else:
        # Still moving: return the round with the highest joint likelihood.
        back = active[best[0][active] > obj[active]]
        if back.size:
            r = solve(back, best[1][back], best[2][back])
            total[back] += r["n_iter"]
            alpha[back] = best[1][back]
            put(back, r)
        dstat[active] = Status.MAX_ITER

    cand = xp.flatnonzero(alpha > 0)
    if cand.size:
        pois = solve(cand, xp.zeros(cand.size), res["coef"][cand])
        total[cand] += pois["n_iter"]
        obj = joint(cand, res["mu"][:, cand], alpha[cand], dstat[cand])
        obj0 = joint(cand, pois["mu"], xp.zeros(cand.size), dstat[cand])
        # NaN-safe: a non-finite adjusted likelihood (singular X^T W X) loses to a finite one.
        ref = xp.where(xp.isfinite(obj), xp.abs(obj), xp.abs(obj0))
        finite0 = xp.isfinite(obj0)
        swap = finite0 & ((obj0 > obj + _TIE * (ref + 1.0)) | ~xp.isfinite(obj))
        k = cand[swap]
        put(k, {key: (v[:, swap] if key == "mu" else v[swap]) for key, v in pois.items()})
        alpha[k] = 0.0
        dstat[k] = Status.ALPHA_ZERO
    res["n_iter"] = total
    return alpha, res, dstat


def _offset(offset, size_factors, n_obs, n_features) -> np.ndarray:
    """Combined offset as (n_obs, 1) or (n_obs, n_features) on the host."""
    total = np.zeros((n_obs, 1))
    if offset is not None:
        off = np.asarray(to_numpy(offset), dtype=np.float64)
        if off.ndim == 0:
            off = np.full((n_obs, 1), float(off))
        elif off.ndim == 1:
            off = off.reshape(-1, 1)
        if off.shape not in ((n_obs, 1), (n_obs, n_features)):
            raise ValueError(f"offset must be scalar, (n_obs,) or (n_obs, n_features), got {off.shape}")
        total = total + off
    if size_factors is not None:
        sf = np.asarray(to_numpy(size_factors), dtype=np.float64)
        if sf.shape != (n_obs,) or not (sf > 0).all() or not np.isfinite(sf).all():
            raise ValueError("size_factors must be (n_obs,), positive and finite")
        total = total + np.log(sf)[:, None]
    if not np.isfinite(total).all():
        raise ValueError("offset has non-finite values")
    return total


DISPERSION_METHODS = ("glmgampoi", "mle")


def _dispersion(family, dispersion, n_features) -> tuple[np.ndarray | None, str | None]:
    """(fixed alpha or None, estimation method or None)."""
    if family == "gaussian":
        if dispersion is not None:
            raise ValueError("dispersion is only for family='nb'; the Gaussian variance is estimated")
        return None, None
    if family in ("poisson", "binomial"):
        if dispersion is not None:
            raise ValueError("dispersion is only for family='nb'")
        return (np.zeros(n_features) if family == "poisson" else None), None
    if dispersion is None:
        raise ValueError(f"family='nb' needs dispersion: a fixed alpha or one of {DISPERSION_METHODS}")
    if isinstance(dispersion, str):
        if dispersion not in DISPERSION_METHODS:
            raise ValueError(f"dispersion must be a number, an array or one of {DISPERSION_METHODS}")
        return None, dispersion
    alpha = np.asarray(to_numpy(dispersion))
    if alpha.dtype == np.bool_:
        raise ValueError(f"dispersion must be a number, an array or one of {DISPERSION_METHODS}, not a bool")
    alpha = np.broadcast_to(alpha.astype(np.float64), (n_features,)).copy()
    if not np.isfinite(alpha).all() or (alpha < 0).any():
        raise ValueError("dispersion must be finite and >= 0")
    return alpha, None
