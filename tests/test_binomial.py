"""Bernoulli GLM (binarized peaks): against R's glm and statsmodels, plus edge cases."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import statsmodels.api as sm
from conftest import HAS_GPU, coef_error_in_se, load_case, rel_error

import cuglm
from cuglm import Status

DATA = load_case("binary")
Y, X, SF = DATA["Y"], DATA["X"], DATA["sf"]
EDGE = DATA["edge"].astype(int)  # all zero, all one, zero in group 1, a single one
LINKS = ["logit", "cloglog"]


def _fit(link, **kwargs):
    # cloglog is the thresholded-Poisson model, so size factors are an exact offset there.
    if link == "cloglog":
        kwargs.setdefault("size_factors", SF)
    return cuglm.fit(kwargs.pop("Y", Y), X, family="binomial", link=link, **{"device": "cpu", **kwargs})


def _identified(coef):
    """Peaks with finite MLEs. Under (quasi-)separation a coefficient drifts towards +-inf
    and its value and SE depend only on when the iterations stop."""
    return np.flatnonzero(np.isfinite(coef).all(axis=1) & (np.abs(coef).max(axis=1, initial=0) < 10))


@pytest.mark.parametrize("link", LINKS)
def test_matches_r_glm(link, device):
    r = load_case(f"binomial_{link}")
    res = _fit(link, device=device)
    ok = np.setdiff1d(_identified(r["coef"]), EDGE)
    assert len(ok) > 50
    assert coef_error_in_se(res.coef[ok], r["coef"][ok], res.se[ok]) < 1e-3
    assert rel_error(res.se[ok], r["se"][ok]) < 1e-5

    # The deviance converges even where the coefficients diverge, so check every peak.
    np.testing.assert_allclose(res.deviance, r["deviance"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res.loglik, r["loglik"], rtol=1e-6, atol=1e-6)
    lrt = res.lrt(DATA["X_reduced"])
    np.testing.assert_allclose(lrt["reduced"].deviance, r["deviance_reduced"], rtol=1e-6, atol=1e-6)
    assert lrt["df"] == 1


def test_edge_peaks():
    for link in LINKS:
        res = _fit(link)
        assert res.status[EDGE[0]] == Status.ALL_ZERO
        assert res.status[EDGE[1]] == Status.ALL_ONE
        assert np.isnan(res.coef[EDGE[:2]]).all()
        np.testing.assert_array_equal(res.deviance[EDGE[:2]], 0.0)
        # Separation and a single 1: fitted, finite, converged on the deviance.
        assert (res.status[EDGE[2:]] == Status.CONVERGED).all()
        assert np.isfinite(res.coef[EDGE[2:]]).all()


@pytest.mark.parametrize("link", LINKS)
def test_matches_statsmodels(link):
    sm_link = sm.families.links.Logit() if link == "logit" else sm.families.links.CLogLog()
    offset = np.log(SF) if link == "cloglog" else None
    res = _fit(link)
    params, bse, dev = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for g in range(4, Y.shape[1]):
            f = sm.GLM(Y[:, g], X, family=sm.families.Binomial(link=sm_link), offset=offset).fit(tol=1e-12)
            params.append(f.params)
            bse.append(f.bse)
            dev.append(f.deviance)
    params, bse = np.array(params), np.array(bse)
    ok = _identified(params)
    assert coef_error_in_se(res.coef[4:][ok], params[ok], bse[ok]) < 1e-3
    assert rel_error(res.se[4:][ok], bse[ok]) < 1e-5
    np.testing.assert_allclose(res.deviance[4:], dev, rtol=1e-6, atol=1e-6)


def test_cloglog_is_thresholded_poisson():
    """With y = [count > 0], cloglog with log(sf) offset recovers the Poisson log-mean."""
    rng = np.random.default_rng(1)
    n = 20000
    Xs = np.column_stack([np.ones(n), rng.integers(0, 2, n)])
    sf = np.exp(rng.normal(scale=0.5, size=n))
    beta = np.array([[-2.0, 0.7], [-0.5, -0.4]])
    Ys = (rng.poisson(sf[:, None] * np.exp(Xs @ beta.T)) > 0).astype(float)
    res = cuglm.fit(Ys, Xs, family="binomial", link="cloglog", size_factors=sf, device="cpu")
    assert np.abs((res.coef - beta) / res.se).max() < 4


def test_sparse_input_and_blocks():
    ref = _fit("logit")
    for Ysp in (sp.csr_matrix(Y), sp.csc_matrix(Y)):
        res = _fit("logit", Y=Ysp, batch_size=9)
        # Separated peaks amplify the rounding differences between block sizes.
        np.testing.assert_allclose(res.coef, ref.coef, rtol=1e-8, atol=1e-8, equal_nan=True)
        np.testing.assert_allclose(res.deviance, ref.deviance, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"family": "binomial", "Y": Y * 2},
        {"family": "binomial", "link": "probit"},
        {"family": "binomial", "dispersion": 0.1},
        {"family": "poisson", "link": "log"},
    ],
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        cuglm.fit(kwargs.pop("Y", Y), X, device="cpu", **kwargs)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
@pytest.mark.parametrize("link", LINKS)
def test_sparse_gpu_kernel_matches_dense_path(link):
    """Sparse input on the GPU takes the fused kernel; it runs the same algorithm."""
    import cupyx.scipy.sparse as cpsp

    ref = _fit(link)
    for Ysp in (sp.csr_matrix(Y), cpsp.csc_matrix(sp.csc_matrix(Y))):
        res = _fit(link, Y=Ysp, device="gpu")
        ok = _identified(ref.coef)
        np.testing.assert_allclose(res.coef[ok], ref.coef[ok], rtol=1e-9, atol=1e-9)
        assert np.isnan(res.coef[EDGE[:2]]).all()
        np.testing.assert_allclose(res.deviance, ref.deviance, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(res.se[ok], ref.se[ok], rtol=1e-9)
        np.testing.assert_array_equal(res.status, ref.status)
        np.testing.assert_array_equal(res.n_iter, ref.n_iter)
        lrt, lrt_ref = res.lrt(DATA["X_reduced"]), ref.lrt(DATA["X_reduced"])
        np.testing.assert_allclose(lrt["stat"], lrt_ref["stat"], atol=1e-9)


def test_sparse_input_must_be_binary():
    with pytest.raises(ValueError, match="0/1"):
        _fit("logit", Y=sp.csr_matrix(Y * 2), device="gpu" if HAS_GPU else "cpu")
