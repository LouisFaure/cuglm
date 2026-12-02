"""cuglm.fit: validate inputs, stream feature blocks through a solver, gather results."""

from __future__ import annotations

from functools import partial

import numpy as np

from ._backend import FeatureMatrix, asarray, default_batch_size, feature_blocks, get_xp, to_numpy
from ._families import FAMILIES
from ._result import GLMResult
from ._solvers import fit_gaussian_block, fit_loglink_block


def fit(
    Y,
    X,
    *,
    family: str = "nb",
    dispersion=None,
    offset=None,
    size_factors=None,
    device: str = "gpu",
    tol: float = 1e-8,
    max_iter: int = 100,
    max_halving: int = 30,
    batch_size: int | None = None,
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
        "gaussian" (identity link), "poisson" or "nb" (log link).
    dispersion
        "nb" only: the overdispersion alpha, Var = mu + alpha mu^2, as a scalar or one value per
        feature. alpha = 0 is Poisson. MASS's theta is 1 / alpha.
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
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    xp = get_xp(device)
    Ym = FeatureMatrix(Y, xp)
    n_obs, n_features = Ym.shape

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
    alpha_host = _dispersion(family, dispersion, n_features)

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
    for start, stop in feature_blocks(n_features, batch_size):
        Yb = Ym.block(start, stop)
        off_b = asarray(offset_host if offset_host.shape[1] == 1 else offset_host[:, start:stop], xp)
        if family == "gaussian":
            res = fit_gaussian_block(Yb, Xd, off_b, xp)
        else:
            if bool((Yb < 0).any()):
                raise ValueError(f"family={family!r} needs non-negative Y")
            res = fit_loglink_block(
                Yb, Xd, X_outer, off_b, asarray(alpha_host[start:stop], xp),
                tol=tol, max_iter=max_iter, max_halving=max_halving, xp=xp,
            )  # fmt: skip
        for key, value in res.items():
            out[key][start:stop] = to_numpy(value)

    refit = partial(
        fit, Y, family=family, dispersion=alpha_host if family == "nb" else None,
        offset=offset_host, device=device, tol=tol, max_iter=max_iter, max_halving=max_halving,
        batch_size=batch_size,
    )  # fmt: skip
    return GLMResult(
        family=family,
        dispersion=alpha_host if family != "gaussian" else None,
        n_obs=n_obs,
        _refit=refit,
        **out,
    )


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


def _dispersion(family, dispersion, n_features) -> np.ndarray | None:
    if family == "gaussian":
        if dispersion is not None:
            raise ValueError("dispersion is only for family='nb'; the Gaussian variance is estimated")
        return None
    if family == "poisson":
        if dispersion is not None:
            raise ValueError("dispersion is only for family='nb'")
        return np.zeros(n_features)
    if dispersion is None or isinstance(dispersion, str):
        raise NotImplementedError(
            "family='nb' needs a fixed overdispersion for now: pass dispersion=alpha "
            "(a scalar or one value per feature). Dispersion estimation is not implemented yet."
        )
    alpha = np.broadcast_to(np.asarray(to_numpy(dispersion), dtype=np.float64), (n_features,)).copy()
    if not np.isfinite(alpha).all() or (alpha < 0).any():
        raise ValueError("dispersion must be finite and >= 0")
    return alpha
