"""cuglm against frozen R output: stats::glm, MASS, glmGamPoi, edgeR and DESeq2.

The data and the R calls are in tests/oracle/make_fixtures.R. All NB cases use the true
alpha of each gene as a fixed dispersion, so every tool solves the same problem.
"""

import numpy as np
import pytest
from conftest import coef_error_in_se, load_case, rel_error

import cuglm
from cuglm import Status

COUNTS = load_case("counts")
EDGE = COUNTS["edge"].astype(int)  # 0: all zero, 1: separated group, 2: very low counts
REGULAR = np.setdiff1d(np.arange(COUNTS["Y"].shape[1]), EDGE)


def _fit(family, device):
    return cuglm.fit(
        COUNTS["Y"],
        COUNTS["X"],
        family=family,
        dispersion=COUNTS["alpha_true"] if family == "nb" else None,
        size_factors=COUNTS["sf"],
        device=device,
    )


@pytest.fixture(scope="module", params=["cpu", "gpu"])
def nb_fit(request):
    if request.param == "gpu":
        from conftest import HAS_GPU

        if not HAS_GPU:
            pytest.skip("no CUDA device")
    return _fit("nb", request.param)


def test_gaussian_matches_glm(device):
    r = load_case("gaussian_glm")
    res = cuglm.fit(r["Y"], r["X"], family="gaussian", offset=r["offset"], device=device)
    assert rel_error(res.coef, r["coef"]) < 1e-10
    assert rel_error(res.se, r["se"]) < 1e-10
    assert rel_error(res.scale, r["dispersion"]) < 1e-10
    assert rel_error(res.deviance, r["deviance"]) < 1e-10
    assert rel_error(res.lrt(r["X_reduced"])["pvalue"], r["f_pvalue"], floor=1e-300) < 1e-8


@pytest.mark.parametrize("family, case", [("poisson", "poisson_glm"), ("nb", "nb_fixed_mass")])
def test_count_glm_matches_r(family, case, device):
    r = load_case(case)
    res = _fit(family, device)
    ok = REGULAR
    assert coef_error_in_se(res.coef[ok], r["coef"][ok], res.se[ok]) < 1e-3
    assert rel_error(res.se[ok], r["se"][ok]) < 1e-5
    # Deviance and log-likelihood on every gene, edge cases included.
    np.testing.assert_allclose(res.deviance, r["deviance"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(res.loglik, r["loglik"], rtol=1e-6, atol=1e-8)
    lrt = res.lrt(COUNTS["X_reduced"])
    assert rel_error(lrt["stat"][ok], (r["deviance_reduced"] - r["deviance"])[ok]) < 1e-5


def test_nb_matches_glmgampoi(nb_fit):
    r = load_case("nb_fixed_glmgampoi")
    ok = REGULAR
    assert coef_error_in_se(nb_fit.coef[ok], r["coef"][ok], nb_fit.se[ok]) < 1e-3
    # glmGamPoi gives the all-zero gene a deviance of ~5e-10 instead of 0, hence atol.
    np.testing.assert_allclose(nb_fit.deviance, r["deviance"], rtol=1e-6, atol=1e-8)


def test_nb_matches_edger(nb_fit):
    r = load_case("nb_fixed_edger")
    ok = REGULAR
    assert coef_error_in_se(nb_fit.coef[ok], r["coef"][ok], nb_fit.se[ok]) < 1e-3
    np.testing.assert_allclose(nb_fit.deviance, r["deviance"], rtol=1e-5, atol=1e-8)  # edgeR stops at 1e-6
    lrt = nb_fit.lrt(COUNTS["X_reduced"])
    assert rel_error(lrt["stat"][ok], r["lrt_stat"][ok]) < 1e-5
    assert rel_error(lrt["pvalue"][ok], r["lrt_pvalue"][ok], floor=1e-300) < 1e-4


def test_nb_matches_deseq2(nb_fit):
    r = load_case("nb_fixed_deseq2")
    ok = REGULAR
    ln2 = np.log(2)
    assert coef_error_in_se(nb_fit.coef[ok], r["coef_log2"][ok] * ln2, nb_fit.se[ok]) < 1e-3
    assert rel_error(nb_fit.se[ok], r["se_log2"][ok] * ln2) < 1e-5
    assert rel_error(-2 * nb_fit.loglik[ok], r["minus2loglik"][ok]) < 1e-8


def test_edge_genes(nb_fit):
    all_zero, separated, low = EDGE
    assert nb_fit.status[all_zero] == Status.ALL_ZERO
    assert np.isnan(nb_fit.coef[all_zero]).all()
    assert nb_fit.deviance[all_zero] == 0
    # Group 1 has no counts: the group coefficient runs off to -inf; the fit still converges
    # on deviance, as R's does, with a huge negative coefficient.
    assert nb_fit.status[separated] == Status.CONVERGED
    assert nb_fit.coef[separated, 1] < -15
    assert nb_fit.status[low] == Status.CONVERGED
    assert (nb_fit.status[REGULAR] == Status.CONVERGED).all()
