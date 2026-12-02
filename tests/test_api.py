"""Input handling: sparse input, blocking, offsets, devices, validation."""

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import HAS_GPU, load_case

import cuglm

COUNTS = load_case("counts")
Y, X, SF, ALPHA = COUNTS["Y"], COUNTS["X"], COUNTS["sf"], COUNTS["alpha_true"]


def _nb(**kwargs):
    kwargs.setdefault("device", "cpu")
    return cuglm.fit(kwargs.pop("Y", Y), X, family="nb", dispersion=ALPHA, size_factors=SF, **kwargs)


REF = _nb()


def _same(a, b, tol=1e-12):
    # Gene 1 is separated (a coefficient near -20 still drifting), so rounding order moves
    # it by ~1e-9; the deviance is converged everywhere.
    np.testing.assert_allclose(a.coef, b.coef, rtol=max(tol, 1e-8), atol=tol, equal_nan=True)
    np.testing.assert_allclose(a.deviance, b.deviance, rtol=tol, atol=tol)
    np.testing.assert_array_equal(a.status, b.status)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_input(fmt):
    _same(_nb(Y=sp.csr_matrix(Y) if fmt == "csr" else sp.csc_matrix(Y)), REF)


def test_feature_blocks_give_the_same_fit():
    _same(_nb(batch_size=7), REF)


def test_offset_matrix_equals_vector():
    off = np.log(SF)
    a = cuglm.fit(Y, X, family="nb", dispersion=ALPHA, offset=off, device="cpu")
    b = cuglm.fit(Y, X, family="nb", dispersion=ALPHA, offset=np.repeat(off[:, None], Y.shape[1], 1), device="cpu")
    _same(a, b)
    _same(a, REF)


def test_nb_with_zero_alpha_is_poisson():
    a = cuglm.fit(Y, X, family="nb", dispersion=0.0, size_factors=SF, device="cpu")
    b = cuglm.fit(Y, X, family="poisson", size_factors=SF, device="cpu")
    _same(a, b)
    np.testing.assert_allclose(a.loglik, b.loglik, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
def test_gpu_matches_cpu():
    import cupy as cp
    import cupyx.scipy.sparse as cpsp

    _same(_nb(device="gpu"), REF, tol=1e-9)
    _same(_nb(Y=cp.asarray(Y), device="gpu"), REF, tol=1e-9)
    _same(_nb(Y=cpsp.csr_matrix(cp.asarray(Y)), device="gpu"), REF, tol=1e-9)


def test_lrt_reduced_fit_keeps_offsets_and_alpha():
    lrt = REF.lrt(COUNTS["X_reduced"])
    direct = cuglm.fit(Y, COUNTS["X_reduced"], family="nb", dispersion=ALPHA, size_factors=SF, device="cpu")
    # The reduced fit starts from the full one, so it stops at a different point within tol.
    np.testing.assert_allclose(lrt["reduced"].deviance, direct.deviance, rtol=1e-9)
    assert lrt["df"] == 1


def test_coef_init_changes_iterations_not_the_fit():
    warm = _nb(coef_init=REF.coef)
    np.testing.assert_allclose(warm.deviance, REF.deviance, rtol=1e-8)  # gene 1 is separated
    assert (warm.n_iter[REF.converged] <= 2).all()
    with pytest.raises(ValueError, match="coef_init"):
        _nb(coef_init=REF.coef[:, :2])


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"family": "nb"}, ValueError),
        ({"family": "nb", "dispersion": "estimate"}, ValueError),
        ({"family": "nb", "dispersion": 0.1, "cox_reid": True}, ValueError),
        ({"family": "nb", "dispersion": -0.1}, ValueError),
        ({"family": "poisson", "dispersion": 0.1}, ValueError),
        ({"family": "gaussian", "dispersion": 0.1}, ValueError),
        ({"family": "binomial"}, ValueError),
        ({"family": "poisson", "size_factors": -SF}, ValueError),
        ({"family": "poisson", "offset": np.zeros(3)}, ValueError),
        ({"family": "poisson", "device": "tpu"}, ValueError),
    ],
)
def test_validation(kwargs, error):
    with pytest.raises(error):
        cuglm.fit(Y, X, **{"device": "cpu", **kwargs})


def test_rank_deficient_design():
    with pytest.raises(ValueError, match="full column rank"):
        cuglm.fit(Y, np.column_stack([X, X[:, 1]]), family="poisson", device="cpu")


def test_negative_counts():
    with pytest.raises(ValueError, match="non-negative"):
        cuglm.fit(-Y, X, family="poisson", device="cpu")
