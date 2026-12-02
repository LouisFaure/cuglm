"""Edge cases found in review: saturated links, warm starts, dispersion boundaries, inputs.

Reference values come from R (MASS 7.3-66, glmGamPoi 1.22.0) or have closed forms.
"""

import subprocess
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import HAS_GPU

import cuglm
from cuglm import Status
from cuglm._backend import solve

gpu = [pytest.mark.gpu, pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")]


def _binomial(Y, X, device, **kwargs):
    """Binomial fit on the dense path (cpu) or the sparse GPU kernel (gpu)."""
    Y = sp.csc_matrix(Y) if device == "gpu" else Y
    return cuglm.fit(Y, X, family="binomial", device=device, **kwargs)


def _separated(n=500, G=60, seed=7):
    """Peaks separated along a continuous covariate x (odd ones with a few stray 1s)."""
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=n), rng.normal(size=n)
    X = np.column_stack([np.ones(n), x, z, rng.integers(0, 2, n)])
    Y = np.empty((n, G))
    for g in range(G):
        Y[:, g] = x > np.quantile(x, rng.uniform(0.7, 0.99))
        if g % 2:
            Y[rng.random(n) < 0.01, g] = 1
    return Y, X


# --- Warm starts -------------------------------------------------------------------------


def test_lrt_warm_start_on_saturated_logit(device):
    """The projected full fit starts the reduced fit deep in the clipped tail; it must not
    stop there (it used to report deviance 300 and p = 2e-66, converged)."""
    x = np.array([-50, -50, -50, -0.1, 0.1, -1, 1, 1, 1, 1.0])
    y = np.array([[0, 0, 0, 1, 0, 0, 1, 1, 1, 1.0]]).T
    X = np.column_stack([np.ones(10), x])
    lrt = cuglm.fit(y, X, family="binomial", device=device).lrt(X[:, :1])
    np.testing.assert_allclose(lrt["reduced"].deviance, 20 * np.log(2), rtol=1e-8)  # 5 ones in 10
    np.testing.assert_allclose(lrt["pvalue"], 0.00152590, rtol=1e-4)


def test_lrt_warm_start_on_nb_marker_gene(device):
    """A gene that is zero in one group: the projected start lands on the mu = 1e50 plateau."""
    rng = np.random.default_rng(0)
    n = 120
    X = np.column_stack([np.ones(n), np.repeat([0, 1], 60), rng.normal(size=n)])
    Y = np.zeros((n, 1))
    Y[:60, 0] = rng.poisson(500, 60)
    full = cuglm.fit(Y, X, family="nb", dispersion=0.1, device=device)
    cold = cuglm.fit(Y, X[:, [0, 2]], family="nb", dispersion=0.1, device=device)
    reduced = full.lrt(X[:, [0, 2]])["reduced"]
    np.testing.assert_allclose(reduced.deviance, cold.deviance, rtol=1e-9)
    assert reduced.converged.all()


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_lrt_under_separation_matches_cold_fits(link):
    Y, X = _separated()
    full = cuglm.fit(Y, X, family="binomial", link=link, device="cpu")
    for cols in ([0, 1, 2], [0, 3], [0, 2, 3]):
        warm = full.lrt(X[:, cols])["reduced"]
        cold = cuglm.fit(Y, X[:, cols], family="binomial", link=link, device="cpu")
        np.testing.assert_allclose(warm.deviance, cold.deviance, rtol=1e-4, atol=1e-4)


def test_coef_init_rows_with_nan_use_the_default_start():
    Y, X = _separated(G=4)
    ref = cuglm.fit(Y, X, family="binomial", device="cpu")
    init = ref.coef.copy()
    init[0, 1] = np.nan  # the whole row falls back, not just this element
    res = cuglm.fit(Y, X, family="binomial", device="cpu", coef_init=init)
    np.testing.assert_allclose(res.deviance, ref.deviance, rtol=1e-6, atol=1e-6)


# --- Saturated links ---------------------------------------------------------------------


def test_cloglog_saturated_cell_carries_no_weight(device):
    """A success at offset 35 has P(y = 1) = 1 to double precision; the MLE ignores it."""
    y = np.array([[0] * 5 + [1] * 5 + [1.0]]).T
    off = np.array([0] * 10 + [35.0])
    res = cuglm.fit(y, np.ones((11, 1)), family="binomial", link="cloglog", offset=off, device=device)
    np.testing.assert_allclose(res.coef[0, 0], np.log(np.log(2)), rtol=1e-8)
    assert res.converged.all()


@pytest.mark.parametrize("off", [30.0, 35.0, 100.0])
def test_cloglog_saturated_success_on_the_kernel(device, off):
    """At offset 30, -log P(y = 0) = exp(30) = 1e13: adding it for y = 0 and taking it back for
    y = 1, as a two-pass kernel did, loses ~1e-3 of the score and deviance."""
    y = np.array([[0] * 5 + [1] * 5 + [1.0]]).T
    offset = np.array([0] * 10 + [off])
    res = _binomial(y, np.ones((11, 1)), device, link="cloglog", offset=offset, tol=1e-12)
    np.testing.assert_allclose(res.coef[0, 0], np.log(np.log(2)), rtol=1e-8)
    np.testing.assert_allclose(res.deviance, 20 * np.log(2), rtol=1e-10)  # 2 log 2 per other cell
    assert res.converged.all()


def test_cloglog_one_deep_cell_on_a_common_peak(device):
    """A y = 0 cell with size factor 60 on a peak open in half the cells. Capping -log P(y = 0)
    at -log(eps), as R's clipping of p does, made the fit stop at -0.373 (R's glm stops
    there too, without converging). The score 50 m q / (1 - q) - 109 m = 0, q = exp(-m), gives
    m = log(159 / 109); a deviance-based stop pins the coefficient to about 1e-6."""
    y = np.array([[1.0] * 50 + [0.0] * 50]).T
    sf = np.array([1.0] * 99 + [60.0])
    res = _binomial(y, np.ones((100, 1)), device, link="cloglog", size_factors=sf, tol=1e-12)
    np.testing.assert_allclose(res.coef[0, 0], np.log(np.log(159 / 109)), rtol=1e-5)
    np.testing.assert_allclose(res.deviance, 197.9953974373, rtol=1e-9)
    assert res.converged.all()


def test_cloglog_lrt_with_a_saturated_failure(device):
    """A failure at offset 4.5 (m = 90) in a group of successes. The capped likelihood gave
    p = 1; the exact one gives 2.75e-5 (deviances from R's optimize, 38.17532 and 55.75673)."""
    y = np.array([[1.0] * 8 + [0.0] * 3]).T
    X = np.column_stack([np.ones(11), [1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0]])
    offset = np.array([0.0] * 10 + [4.5])
    res = _binomial(y, X, device, link="cloglog", offset=offset)
    lrt = res.lrt(X[:, :1])
    np.testing.assert_allclose(res.deviance, 38.17532, rtol=1e-6)
    np.testing.assert_allclose(lrt["reduced"].deviance, 55.75673, rtol=1e-6)
    np.testing.assert_allclose(lrt["pvalue"], 2.7527e-5, rtol=1e-3)


def test_logit_misclassified_saturated_cell(device):
    """A failure at offset 35 has P(y = 1) = 1 - 6e-16: its score is -1 whatever the intercept,
    so the MLE solves 50 - 99 p = 1, p = 49/99 (R: -0.020203). Halving used to accept steps
    of no length and stop at -0.0136, reported converged."""
    y = np.array([[1.0] * 50 + [0.0] * 50]).T
    res = _binomial(y, np.ones((100, 1)), device, offset=np.array([0.0] * 99 + [35.0]), tol=1e-12)
    np.testing.assert_allclose(res.coef[0, 0], np.log(49 / 50), rtol=1e-8)
    assert res.converged.all()


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_separation_never_reports_converged_with_nan_se(link):
    Y, X = _separated(G=120, seed=1)
    res = cuglm.fit(Y, X, family="binomial", link=link, device="cpu")
    assert not (res.converged & ~np.isfinite(res.se).all(axis=1)).any()
    assert np.isfinite(res.deviance).all()


@pytest.mark.parametrize("link", ["logit", "cloglog"])
@pytest.mark.parametrize("device_", [pytest.param("gpu", marks=gpu)])
def test_sparse_kernel_matches_dense_path_under_separation(link, device_):
    Y, X = _separated()
    ref = cuglm.fit(Y, X, family="binomial", link=link, device="cpu")
    res = cuglm.fit(sp.csc_matrix(Y), X, family="binomial", link=link, device=device_)
    np.testing.assert_array_equal(res.status, ref.status)
    np.testing.assert_allclose(res.deviance, ref.deviance, rtol=1e-6, atol=1e-8)
    lrt, lrt_ref = res.lrt(X[:, [0, 3]]), ref.lrt(X[:, [0, 3]])
    np.testing.assert_allclose(lrt["reduced"].deviance, lrt_ref["reduced"].deviance, rtol=1e-6, atol=1e-8)


def test_cloglog_deviance_matches_closed_form(device):
    """Single column X = (0, 1, 1), y = (0, 0, 1), offset (3.56, 0, 0): the first cell's
    deviance is 2 exp(3.56) whatever the coefficient, and the rest has an MLE of log(log 2)."""
    res = cuglm.fit(
        np.array([[0, 0, 1.0]]).T, np.array([[0, 1, 1.0]]).T, family="binomial", link="cloglog",
        offset=np.array([3.56, 0, 0]), device=device,
    )  # fmt: skip
    np.testing.assert_allclose(res.deviance, 2 * np.exp(3.56) + 4 * np.log(2), rtol=1e-8)


def test_constant_response_without_intercept_is_fitted(device):
    """X = (-1, 1, -1, 1) cannot send every eta to -inf, so all-zero y has a finite MLE, 0."""
    res = cuglm.fit(np.zeros((4, 1)), np.array([[-1, 1, -1, 1.0]]).T, family="binomial", device=device)
    np.testing.assert_allclose(res.coef, 0.0, atol=1e-8)
    np.testing.assert_allclose(res.deviance, 8 * np.log(2), rtol=1e-10)
    assert res.status[0] == Status.CONVERGED


def test_singular_systems_do_not_abort_the_batch():
    A = np.stack([np.eye(2), np.zeros((2, 2)), 2 * np.eye(2)])
    x = solve(A, np.ones((3, 2, 1)), np)
    np.testing.assert_allclose(x[[0, 2], :, 0], [[1, 1], [0.5, 0.5]])
    assert np.isnan(x[1]).all()


# --- Dispersion boundaries -----------------------------------------------------------------


def test_mle_finds_an_interior_maximum_beyond_a_dip(device):
    """The score at alpha = 1e-8 is negative, but MASS::glm.nb finds alpha = 12.82475
    (theta = 0.07797) with a far higher likelihood than the Poisson fit."""
    Y = np.array([[100, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]]).T
    sf = np.array([100.0] + [1.0] * 10)
    res = cuglm.fit(Y, np.ones((11, 1)), family="nb", dispersion="mle", size_factors=sf, device=device)
    np.testing.assert_allclose(res.dispersion, 12.82475, rtol=1e-6)
    np.testing.assert_allclose(res.loglik, -14.83034, rtol=1e-6)


def test_glmgampoi_falls_back_without_cox_reid_when_unbounded(device):
    """The Cox-Reid adjusted likelihood increases without bound here; glmGamPoi 1.22.0 then
    estimates alpha without the adjustment and returns 3.915764."""
    X = np.column_stack([np.ones(5), [0, 1, 0, -1, 0], [0, 0, 1, 0, -1]])
    res = cuglm.fit(np.array([[2, 0, 0, 0, 0.0]]).T, X, family="nb", dispersion="glmgampoi", device=device)
    np.testing.assert_allclose(res.dispersion, 3.915764, rtol=1e-6)
    assert res.dispersion_status[0] == Status.NO_COX_REID


@pytest.mark.parametrize("scale", [1.0, 1e-2, 1e-6, 100.0])
@pytest.mark.parametrize(
    "counts, sf0, alpha, loglik",
    [
        ([20, 3] + [0] * 9, 50.0, 3.704612, -10.82801),  # MASS::glm.nb
        ([500, 5, 0], 1150.0, 1.438318, -12.07169),  # MASS::glm.nb
    ],
)
def test_mle_is_invariant_to_scaling_the_size_factors(device, scale, counts, sf0, alpha, loglik):
    """Scaling every size factor only shifts the intercept. A grid one decade apart could put
    both neighbours of the maximum below alpha = 0 and return 0 for some scales."""
    Y = np.array([counts], dtype=float).T
    sf = np.array([sf0] + [1.0] * (len(counts) - 1)) * scale
    res = cuglm.fit(Y, np.ones((len(counts), 1)), family="nb", dispersion="mle", size_factors=sf, device=device)
    np.testing.assert_allclose(res.dispersion, alpha, rtol=1e-6)
    np.testing.assert_allclose(res.loglik, loglik, rtol=1e-6)


def test_singular_cox_reid_does_not_abort_the_batch(device):
    """The second feature's X^T W X is singular (mu ~ e^-80 in half the cells); the first must
    get the same estimate as on its own, and the second falls back to no adjustment."""
    X = np.column_stack([np.ones(4), [1, 1, 0, 2]])
    Y = np.array([[1, 2, 1, 2], [1, 2, 0, 0]], dtype=float).T
    offset = np.column_stack([np.zeros(4), [0, 0, -80, -80]])
    res = cuglm.fit(Y, X, family="nb", dispersion="glmgampoi", offset=offset, device=device)
    alone = cuglm.fit(Y[:, :1], X, family="nb", dispersion="glmgampoi", device=device)
    np.testing.assert_allclose(res.dispersion[0], alone.dispersion[0], atol=1e-12)
    assert res.dispersion_status[1] == Status.NO_COX_REID
    assert np.isfinite(res.dispersion).all()


def test_dispersion_series_handles_fractional_counts():
    from cuglm._dispersion import _d_terms

    d, ad1 = _d_terms(np.array([5e-5, 0.3]), np.array([100.0, 2.0]), np)
    # D(y, alpha) = y - r [digamma(y + r) - digamma(r)], r = 1 / alpha, from scipy directly.
    from scipy.special import digamma

    y, r = np.array([5e-5, 0.3]), np.array([0.01, 0.5])
    np.testing.assert_allclose(d, y - r * (digamma(y + r) - digamma(r)), rtol=1e-8)


# --- Inputs ----------------------------------------------------------------------------------

Y0, X0 = np.ones((10, 2)), np.column_stack([np.ones(10), np.arange(10) % 2])


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"batch_size": -1}, "batch_size"),
        ({"batch_size": 0}, "batch_size"),
        ({"tol": 0}, "tol"),
        ({"max_iter": -1}, "max_iter"),
        ({"Y": np.array([[0, np.nan, 0, 0, 1, 2, 0, 1, 0, 0.0]]).T}, "non-finite"),
        ({"Y": np.array([[0, np.inf, 0, 0, 1, 2, 0, 1, 0, 0.0]]).T}, "non-finite"),
        ({"X": np.ones((10, 0))}, "at least one column"),
        ({"family": "nb", "dispersion": True}, "bool"),
        ({"family": "nb", "dispersion": np.array([True, False])}, "bool"),
        ({"size_factors": np.ones((2, 5))}, "size_factors"),
    ],
)
def test_input_validation(kwargs, match):
    args = {"family": "poisson", "device": "cpu", **kwargs}
    with pytest.raises(ValueError, match=match):
        cuglm.fit(args.pop("Y", Y0), args.pop("X", X0), **args)


def test_gaussian_rejects_nan():
    with pytest.raises(ValueError, match="non-finite"):
        cuglm.fit(np.array([[1.0, np.nan, 2, 3, 4, 5, 6, 7, 8, 9]]).T, X0, family="gaussian", device="cpu")


def test_lrt_and_wald_validate_before_fitting():
    res = cuglm.fit(Y0, X0, family="poisson", device="cpu")
    with pytest.raises(ValueError, match="fewer columns"):
        res.lrt(X0)
    with pytest.raises(ValueError, match="X_reduced"):
        res.lrt(np.ones(10))
    with pytest.raises(ValueError, match="contrast"):
        res.wald(np.ones((1, 1, 2)))


def test_multi_row_wald_with_a_singular_feature():
    """The first feature is constant, so its covariance is 0; the second is still tested."""
    X = np.column_stack([np.ones(10), np.repeat([0, 1], 5), np.tile([0, 1], 5)])
    Y = np.column_stack([np.zeros(10), np.random.default_rng(0).normal(size=10)])
    with np.errstate(divide="ignore"):  # the constant feature's loglik is +inf
        p = cuglm.fit(Y, X, family="gaussian", device="cpu").wald([[0, 1, 0], [0, 0, 1]])["pvalue"]
    assert np.isnan(p[0]) and np.isfinite(p[1])


@pytest.mark.parametrize(
    "X, expected",
    [
        (np.eye(2)[[0, 1, 0, 1]] * 1e-10, True),
        # Feasible only through the tiny first column, which HiGHS dropped: it is not.
        (np.array([[4e-8, -1], [-2e-8, 1], [-8e-10, 0.01]]), False),
        (np.array([[1.0, 0], [0, 0]]), False),  # a zero row
    ],
)
def test_can_diverge_is_scale_invariant(X, expected):
    from cuglm._backend import can_diverge

    assert can_diverge(X) is expected
    assert can_diverge(X * np.array([1e8, 1.0])) is expected


def test_all_zero_response_with_a_finite_mle_is_fitted():
    X = np.array([[4e-8, -1], [-2e-8, 1], [-8e-10, 0.01]])
    res = cuglm.fit(np.zeros((3, 1)), X, family="binomial", device="cpu")
    assert res.status[0] == Status.CONVERGED
    np.testing.assert_allclose(res.deviance, 1.665579, rtol=1e-6)


def test_cpu_path_does_not_import_cupy():
    code = (
        "import sys, numpy as np, cuglm\n"
        "cuglm.fit(np.ones((6, 1)), np.ones((6, 1)), family='poisson', device='cpu')\n"
        "print('cupy' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.int64, bool, np.float32])
def test_sparse_gpu_accepts_any_binary_dtype(dtype):
    rng = np.random.default_rng(0)
    Yb = rng.random((60, 5)) < 0.3
    X = np.column_stack([np.ones(60), np.arange(60) % 2, rng.normal(size=60)])
    ref = cuglm.fit(Yb.astype(float), X, family="binomial", device="cpu")
    res = cuglm.fit(sp.csr_matrix(Yb.astype(dtype)), X, family="binomial", device="gpu")
    np.testing.assert_allclose(res.coef, ref.coef, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("data", [np.array([2**30 + 1, -(2**30), 1], dtype=np.int64), np.array([True] * 3)])
def test_sparse_duplicates_are_summed_in_their_own_dtype(device, data):
    """Rows (0, 0, 2): entry 0 is 1 (int64, 2^30 + 1 - 2^30, which float32 rounds to 0) or
    True (bool duplicates, which a float sum makes 2). Two successes in five."""
    Y = sp.csc_matrix((data, np.array([0, 0, 2]), np.array([0, 3])), shape=(5, 1))
    res = cuglm.fit(Y, np.ones((5, 1)), family="binomial", device=device)
    np.testing.assert_allclose(res.coef, np.log(2 / 3), rtol=1e-8)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
def test_sparse_gpu_input_is_not_modified_and_strides_are_honoured():
    import cupy as cp
    import cupyx.scipy.sparse as cpsp

    # A duplicate and an explicit zero: the caller's matrix keeps all four stored entries.
    M = cpsp.csc_matrix((cp.array([1.0, 0.0, 1.0, 1.0]), cp.array([3, 1, 3, 0]), cp.array([0, 2, 4])), shape=(6, 2))
    cuglm.fit(M, np.ones((6, 1)), family="binomial", device="gpu")
    assert M.nnz == 4

    # Row indices given as a strided view must be read as the values they hold.
    X = np.column_stack([np.ones(8), [0, 1, 0, 0, 1, 1, 0, 0]])
    buf = cp.zeros(6, dtype=cp.int32)
    buf[::2] = cp.array([1, 4, 6], dtype=cp.int32)
    strided = cpsp.csc_matrix((cp.ones(3), buf[::2], cp.array([0, 3])), shape=(8, 1))
    dense = np.zeros((8, 1))
    dense[[1, 4, 6]] = 1
    np.testing.assert_allclose(
        cuglm.fit(strided, X, family="binomial", device="gpu").coef,
        cuglm.fit(dense, X, family="binomial", device="cpu").coef,
        rtol=1e-10,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
def test_sparse_gpu_warns_on_dense_fallback():
    Y = sp.csr_matrix((np.random.default_rng(0).random((30, 3)) < 0.4).astype(float))
    with pytest.warns(UserWarning, match="falling back to dense"):
        cuglm.fit(Y, np.ones((30, 1)), family="binomial", offset=np.zeros((30, 3)), device="gpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cuglm.fit(Y, np.ones((30, 1)), family="binomial", device="gpu")
