"""cuglm.fit: validate inputs, stream feature blocks through a solver, gather results."""

from __future__ import annotations

from functools import partial

import numpy as np

from ._backend import FeatureMatrix, asarray, default_batch_size, feature_blocks, get_xp, is_sparse, to_numpy
from ._dispersion import estimate_dispersion_block, moment_dispersion
from ._families import FAMILIES, LINKS, Binomial, NegativeBinomial
from ._result import GLMResult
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
        glm and of glmGamPoi. Each step is halved up to max_halving times while it raises the
        deviance.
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
    if np.linalg.matrix_rank(X_host) < n_coef:
        raise ValueError("X is not of full column rank")
    if n_obs <= n_coef:
        raise ValueError(f"need more observations ({n_obs}) than coefficients ({n_coef})")

    offset_host = _offset(offset, size_factors, n_obs, n_features)
    if coef_init is not None:
        coef_init = np.asarray(to_numpy(coef_init), dtype=np.float64)
        if coef_init.shape != (n_features, n_coef):
            raise ValueError(f"coef_init must be (n_features, n_coef) = {(n_features, n_coef)}, got {coef_init.shape}")
    alpha_host, method = _dispersion(family, dispersion, n_features)
    if method is None and cox_reid is not None:
        raise ValueError("cox_reid only applies when the dispersion is estimated")
    if cox_reid is None:
        cox_reid = method == "glmgampoi"
    cr_factor = (GLMGAMPOI_CR_FACTOR if method == "glmgampoi" else 1.0) if cox_reid else 0.0
    if method is not None:
        alpha_host = np.empty(n_features)
        xim = 1.0 / np.exp(offset_host).mean()

    # Sparse 0/1 input on the GPU: a fused kernel that never densifies Y.
    if family == "binomial" and xp is not np and is_sparse(Y) and offset_host.shape[1] == 1 and n_coef <= MAX_COEF:
        res = fit_binomial_sparse(
            as_binary_csc(Y), X_host, offset_host[:, 0], link,
            tol=tol, max_iter=max_iter, max_halving=max_halving, coef_init=coef_init,
        )  # fmt: skip
        out = {key: to_numpy(value) for key, value in res.items()}
        return _result(Y, X_host, family, link, None, offset_host, out, None, opts)

    Ym = FeatureMatrix(Y, xp)
    Xd = asarray(X_host, xp)
    X_outer = (Xd[:, :, None] * Xd[:, None, :]).reshape(n_obs, n_coef * n_coef)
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
    }
    disp_status = np.empty(n_features, dtype=np.int8) if method is not None else None
    for start, stop in feature_blocks(n_features, batch_size):
        Yb = Ym.block(start, stop)
        off_b = asarray(offset_host if offset_host.shape[1] == 1 else offset_host[:, start:stop], xp)
        if family == "gaussian":
            res = fit_gaussian_block(Yb, Xd, off_b, xp)
        else:
            if family == "binomial":
                if bool(((Yb != 0) & (Yb != 1)).any()):
                    raise ValueError("family='binomial' needs a 0/1 response")
            elif bool((Yb < 0).any()):
                raise ValueError(f"family={family!r} needs non-negative Y")
            fit_block = partial(
                fit_irls_block, Yb, Xd, X_outer, off_b,
                tol=tol, max_iter=max_iter, max_halving=max_halving, xp=xp,
                B_init=None if coef_init is None else asarray(coef_init[start:stop], xp),
            )  # fmt: skip
            if family == "binomial":
                res = fit_block(Binomial(link, xp))
            elif method is None:
                res = fit_block(NegativeBinomial(asarray(alpha_host[start:stop], xp), xp))
            else:
                solve = partial(_fit_nb, fit_block, xp)
                alpha_b, res, dstat = _estimate(Yb, Xd, X_outer, solve, method, cr_factor, xim, xp)
                alpha_host[start:stop] = to_numpy(alpha_b)
                disp_status[start:stop] = to_numpy(dstat)
            res.pop("mu")
        for key, value in res.items():
            out[key][start:stop] = to_numpy(value)

    return _result(Y, X_host, family, link, alpha_host, offset_host, out, disp_status, opts)


def _result(Y, X, family, link, alpha, offset, out, disp_status, opts):
    """Package the per-feature arrays, with the refit that lrt() uses for a reduced design."""
    dispersion = alpha if family == "nb" else None

    def refit(X_reduced):
        # Same settings, offsets and NB alpha. Start from the full fit's linear predictor
        # projected onto the reduced design: coef @ lstsq(X_reduced, X).T.
        X_reduced = np.asarray(to_numpy(X_reduced), dtype=np.float64)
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


def _fit_nb(fit_block, xp, alpha, **kwargs):
    return fit_block(NegativeBinomial(alpha, xp), **kwargs)


def _estimate(Yb, Xd, X_outer, solve, method, cr_factor, xim, xp):
    """Estimate alpha for one block. Returns (alpha, fit at alpha, dispersion status)."""
    res = solve(moment_dispersion(Yb, xim, xp))
    alpha_prev = None
    for _ in range(1 if method == "glmgampoi" else _JOINT_MAX_ITER):
        alpha, _, dstat = estimate_dispersion_block(
            Yb, res["mu"], Xd, X_outer, cr_factor=cr_factor, tol=_DISP_TOL, max_iter=_DISP_MAX_ITER, xp=xp
        )
        res = solve(alpha, B_init=res["coef"])
        if alpha_prev is not None:
            moved = xp.abs(xp.log(xp.maximum(alpha, 1e-300)) - xp.log(xp.maximum(alpha_prev, 1e-300)))
            if not bool((moved > _JOINT_TOL).any()):
                break
        alpha_prev = alpha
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
        sf = np.asarray(to_numpy(size_factors), dtype=np.float64).reshape(-1)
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
    alpha = np.broadcast_to(np.asarray(to_numpy(dispersion), dtype=np.float64), (n_features,)).copy()
    if not np.isfinite(alpha).all() or (alpha < 0).any():
        raise ValueError("dispersion must be finite and >= 0")
    return alpha, None
