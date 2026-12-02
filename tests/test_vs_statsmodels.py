"""cuglm against statsmodels GLM, fitted live one feature at a time."""

import warnings

import numpy as np
import pytest
import statsmodels.api as sm
from conftest import coef_error_in_se, rel_error

import cuglm


def _data(seed=0, n=150, G=25):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.integers(0, 2, n), rng.normal(size=n), rng.normal(size=n)])
    sf = np.exp(rng.normal(scale=0.3, size=n))
    beta = np.column_stack([rng.uniform(0, 4, G), rng.normal(0, 0.5, (G, 3))])
    alpha = np.exp(rng.uniform(np.log(0.01), np.log(1.0), G))
    mu = np.exp(X @ beta.T) * sf[:, None]
    Y = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mu)).astype(np.float64)
    Yg = X @ beta.T + rng.normal(size=(n, G)) * rng.uniform(0.5, 3, G)
    return X, sf, alpha, Y, Yg


X, SF, ALPHA, Y, YG = _data()
OFFSET = np.log(SF)


def _sm_fits(family):
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in range(Y.shape[1]):
            if family == "gaussian":
                m = sm.GLM(YG[:, g], X, family=sm.families.Gaussian(), offset=OFFSET)
            elif family == "poisson":
                m = sm.GLM(Y[:, g], X, family=sm.families.Poisson(), offset=OFFSET)
            else:
                m = sm.GLM(Y[:, g], X, family=sm.families.NegativeBinomial(alpha=ALPHA[g]), offset=OFFSET)
            fits.append(m.fit(tol=1e-12, maxiter=200, use_t=family == "gaussian"))
    return fits


@pytest.mark.parametrize("family", ["gaussian", "poisson", "nb"])
def test_matches_statsmodels(family, device):
    fits = _sm_fits(family)
    res = cuglm.fit(
        YG if family == "gaussian" else Y,
        X,
        family=family,
        dispersion=ALPHA if family == "nb" else None,
        offset=OFFSET,
        device=device,
    )
    params = np.array([f.params for f in fits])
    bse = np.array([f.bse for f in fits])
    assert coef_error_in_se(res.coef, params, bse) < 1e-3
    assert rel_error(res.se, bse) < 1e-5
    assert rel_error(res.deviance, np.array([f.deviance for f in fits])) < 1e-8
    if family != "gaussian":  # statsmodels' Gaussian llf uses a different scale estimate
        assert rel_error(res.loglik, np.array([f.llf for f in fits])) < 1e-8

    # Two-sided Wald test of each coefficient. z inherits the coefficient tolerance (1e-3 SE).
    # p-values reach 1e-290 here, so they are compared on the log scale.
    for k in range(X.shape[1]):
        w = res.wald(np.eye(X.shape[1])[k])
        np.testing.assert_allclose(w["stat"], [f.tvalues[k] for f in fits], rtol=0, atol=1e-3)
        _assert_log_p_close(w["pvalue"], [f.pvalues[k] for f in fits])

    # Joint test of two contrasts.
    C = np.array([[0, 1, 0, 0], [0, 0, 1, -1]], dtype=float)
    joint = res.wald(C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.array([float(np.squeeze(f.wald_test(C, scalar=True).pvalue)) for f in fits])
    _assert_log_p_close(joint["pvalue"], ref)


def _assert_log_p_close(p, ref, rtol=1e-3):
    p, ref = np.asarray(p), np.asarray(ref)
    tiny = ref < 1e-300  # both underflow to 0 or near it
    assert (p[tiny] < 1e-290).all()
    np.testing.assert_allclose(np.log(p[~tiny]), np.log(ref[~tiny]), rtol=rtol, atol=1e-3)
