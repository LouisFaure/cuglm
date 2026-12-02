"""Fit results and the tests built on them. Per-feature outputs live on the host (NumPy)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ._backend import solve


class Status:
    """Per-feature fit status, the values of GLMResult.status."""

    CONVERGED = 0
    MAX_ITER = 1  # hit max_iter before the deviance criterion was met
    ALL_ZERO = 2  # every count is zero: the intercept's MLE is -inf, so coef and cov are NaN
    STALLED = 3  # step halving could not lower the deviance; the last accepted fit is kept
    ALPHA_ZERO = 4  # dispersion_status only: no overdispersion detected, alpha set to 0
    ALL_ONE = 5  # binomial: every y is 1, the mirror of ALL_ZERO (coef and cov are NaN)
    # dispersion_status only: the Cox-Reid adjusted likelihood kept increasing up to alpha = 1e16,
    # or could not be computed (non-finite X^T W X), so alpha was estimated without the
    # adjustment, as glmGamPoi falls back to. alpha may be 0. A singular X^T W X (a patient
    # with no counts) is not a reason: the adjustment is taken on its identified directions.
    NO_COX_REID = 6
    ALPHA_MAX = 7  # dispersion_status only: the likelihood still increases at alpha = 1e16
    # The fit converged, but the Fisher information there is singular to rounding (cells deep in
    # a saturated tail leave a combination of coefficients unidentified, such as a patient whose
    # cells have no counts). cov and se are NaN for the coefficients involved, and so are Wald
    # tests that use them; the others keep their variances. The likelihood is maximised, so
    # deviance, loglik and lrt() stand.
    SINGULAR = 8


_NO_MLE = (Status.ALL_ZERO, Status.ALL_ONE)


@dataclass
class GLMResult:
    """One GLM per feature.

    Attributes
    ----------
    family
        "gaussian", "poisson", "nb" or "binomial".
    link
        "binomial" only: "logit" or "cloglog"; None otherwise.
    coef
        (n_features, n_coef). Natural-log scale for "poisson" and "nb".
    cov
        (n_features, n_coef, n_coef) covariance of coef.
    deviance, loglik
        (n_features,).
    scale
        (n_features,). Residual variance for "gaussian", 1 otherwise.
    dispersion
        (n_features,) NB overdispersion alpha (Var = mu + alpha mu^2); 0 for "poisson";
        None for "gaussian" and "binomial".
    df_resid
        n_obs - n_coef.
    n_iter, status
        (n_features,). See Status. n_iter counts every Fisher-scoring iteration spent on the
        feature: a restart from the default start, and each refit of an estimated dispersion.
    dispersion_status
        (n_features,) when alpha was estimated, else None. See Status. ALPHA_ZERO: alpha was
        set to 0, because the score at alpha = 1e-8 was not positive ("glmgampoi"), or because
        the Poisson fit had the higher likelihood ("mle").
    """

    family: str
    coef: np.ndarray
    cov: np.ndarray
    deviance: np.ndarray
    loglik: np.ndarray
    scale: np.ndarray
    dispersion: np.ndarray | None
    n_obs: int
    n_iter: np.ndarray
    status: np.ndarray
    _refit: Callable[[np.ndarray], GLMResult] = field(repr=False, compare=False)
    dispersion_status: np.ndarray | None = None
    link: str | None = None

    @property
    def n_coef(self) -> int:
        return self.coef.shape[1]

    @property
    def df_resid(self) -> int:
        return self.n_obs - self.n_coef

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diagonal(self.cov, axis1=1, axis2=2))

    @property
    def converged(self) -> np.ndarray:
        return self.status == Status.CONVERGED

    def wald(self, contrast) -> dict[str, np.ndarray]:
        """Wald test of contrast @ coef = 0 for every feature.

        contrast is a vector of length n_coef (one estimate per feature, two-sided test) or a
        (k, n_coef) matrix (joint test of k contrasts). Gaussian fits use t and F distributions
        with df_resid degrees of freedom, as R's summary.glm and anova do; the others use the
        normal and chi-squared.
        """
        C = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
        if C.ndim != 2 or C.shape[1] != self.n_coef:
            raise ValueError(f"contrast must have {self.n_coef} columns, got shape {C.shape}")
        if not np.isfinite(C).all():
            raise ValueError("contrast must be finite")
        norms = np.linalg.norm(C, axis=1, keepdims=True)
        # Rows scaled to unit length first: the rank's tolerance is relative to the largest row.
        if C.shape[0] == 0 or (norms == 0).any() or np.linalg.matrix_rank(C / norms) < C.shape[0]:
            # Dependent rows test the same null with too many degrees of freedom.
            raise ValueError("contrast rows must be non-empty and linearly independent")
        est = self.coef @ C.T  # (G, k)
        # Only the coefficients the contrast uses: a SINGULAR fit has NaN cov for unidentified
        # coefficients, and 0 * NaN would spread to every test.
        used = (C != 0).any(axis=0)
        Cu = C[:, used]
        var = np.einsum("ki,gij,lj->gkl", Cu, self.cov[:, used][:, :, used], Cu)  # (G, k, k)
        gaussian = self.family == "gaussian"
        if C.shape[0] == 1:
            se = np.sqrt(var[:, 0, 0])
            stat = est[:, 0] / se
            dist = stats.t(self.df_resid) if gaussian else stats.norm()
            pvalue = 2.0 * dist.sf(np.abs(stat))
            return {"estimate": est[:, 0], "se": se, "stat": stat, "pvalue": pvalue}
        k = C.shape[0]
        # A singular covariance (one feature's) gives NaN for that feature only.
        chi2 = np.einsum("gk,gk->g", est, solve(var, est[:, :, None], np)[:, :, 0])
        if gaussian:
            stat = chi2 / k
            pvalue = stats.f.sf(stat, k, self.df_resid)
        else:
            stat = chi2
            pvalue = stats.chi2.sf(stat, k)
        return {"estimate": est, "stat": stat, "df": k, "pvalue": pvalue}

    def lrt(self, X_reduced) -> dict[str, np.ndarray]:
        """Likelihood ratio test against a nested design, refitted with the same offsets and
        the same NB alpha.

        Poisson, NB and binomial: stat = deviance(reduced) - deviance(full), chi-squared with
        df = n_coef - n_coef(reduced). Gaussian: the F test of R's anova(test = "F").
        Nesting is not checked: X_reduced must span a subspace of the full design.
        Features that are ALL_ZERO or ALL_ONE in either fit (no finite MLE) get NaN.
        """
        reduced = self._refit(X_reduced)
        df = self.n_coef - reduced.n_coef
        if df <= 0:
            raise ValueError("X_reduced must have fewer columns than the full design")
        diff = reduced.deviance - self.deviance
        if self.family == "gaussian":
            stat = (diff / df) / (self.deviance / self.df_resid)
            pvalue = stats.f.sf(stat, df, self.df_resid)
        else:
            stat = diff
            pvalue = stats.chi2.sf(np.maximum(stat, 0.0), df)
        degenerate = np.isin(self.status, _NO_MLE) | np.isin(reduced.status, _NO_MLE)
        stat = np.where(degenerate, np.nan, stat)
        pvalue = np.where(degenerate, np.nan, pvalue)
        return {"stat": stat, "df": df, "pvalue": pvalue, "reduced": reduced}
