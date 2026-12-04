"""NB dispersion estimation: against glmGamPoi and MASS, and the score against mpmath."""

import mpmath as mp
import numpy as np
import pytest
from conftest import coef_error_in_se, load_case

import cuglm
from cuglm import Status
from cuglm._dispersion import score_and_hessian

COUNTS = load_case("counts")
EDGE = COUNTS["edge"].astype(int)
REGULAR = np.setdiff1d(np.arange(COUNTS["Y"].shape[1]), EDGE)

# (R case, cuglm arguments, relative tolerance on alpha). glmGamPoi stops its optimiser
# (nlminb) at about 1e-5 relative; MASS::glm.nb is converged much further.
CASES = [
    ("nb_mle_glmgampoi_cr", {"dispersion": "glmgampoi"}, 1e-4),
    ("nb_mle_glmgampoi_nocr", {"dispersion": "glmgampoi", "cox_reid": False}, 1e-4),
    ("nb_mle_mass", {"dispersion": "mle"}, 1e-6),
]


@pytest.mark.parametrize("case, kwargs, rtol", CASES, ids=[c[0] for c in CASES])
def test_dispersion_matches_r(case, kwargs, rtol, device):
    r = load_case(case)
    res = cuglm.fit(COUNTS["Y"], COUNTS["X"], family="nb", size_factors=COUNTS["sf"], device=device, **kwargs)
    ref = r["alpha"]
    # MASS gives NaN where glm.nb fails (the all-zero and the separated gene); those are
    # checked separately below, not as "alpha = 0".
    fitted = np.isfinite(ref)

    # Where R finds overdispersion, the same alpha. Where R's alpha is ~0 (below 1e-5),
    # cuglm reports exactly 0: no interior maximum.
    od = fitted & (ref > 1e-5)
    np.testing.assert_allclose(res.dispersion[od], ref[od], rtol=rtol)
    assert (res.dispersion[fitted & ~od] == 0).all()
    # ALPHA_ZERO only where R's alpha is ~0, or on the separated gene where MASS fails.
    assert set(np.flatnonzero(res.dispersion_status == Status.ALPHA_ZERO)) <= set(np.flatnonzero(~od))
    assert res.dispersion_status[EDGE[0]] == Status.ALL_ZERO
    assert set(res.dispersion_status[REGULAR]) <= {Status.CONVERGED, Status.ALPHA_ZERO}

    ok = REGULAR
    assert coef_error_in_se(res.coef[ok], r["coef"][ok], res.se[ok]) < 1e-3
    if "deviance" in r:  # the deviance at alpha moves with alpha, so the same tolerance
        np.testing.assert_allclose(res.deviance, r["deviance"], rtol=rtol, atol=1e-8)
    if "se" in r:  # MASS: standard errors and 2 log-likelihood at the joint MLE
        np.testing.assert_allclose(res.se[ok], r["se"][ok], rtol=1e-5)
        # Where theta runs off to ~1e16, MASS's twologlik loses all digits (lgamma
        # cancellation), so compare it where MASS finds overdispersion.
        ll = np.intersect1d(ok, np.flatnonzero(od))
        np.testing.assert_allclose(2 * res.loglik[ll], r["twologlik"][ll], rtol=1e-8)


def test_lrt_reuses_the_estimated_dispersion():
    res = cuglm.fit(
        COUNTS["Y"], COUNTS["X"], family="nb", dispersion="glmgampoi", size_factors=COUNTS["sf"], device="cpu"
    )
    reduced = res.lrt(COUNTS["X_reduced"])["reduced"]
    np.testing.assert_array_equal(reduced.dispersion, res.dispersion)
    assert reduced.dispersion_status is None  # fixed, not re-estimated


def _reference_score(y, mu, alpha):
    """d loglik / d log(alpha) and its derivative, from the textbook form at 50 digits."""
    mp.mp.dps = 50
    a = mp.mpf(alpha)
    r = 1 / a
    s = h = mp.mpf(0)
    for yi, mi in zip(y, mu, strict=True):
        yi, mi = mp.mpf(int(yi)), mp.mpf(float(mi))
        dl_dr = mp.digamma(yi + r) - mp.digamma(r) + mp.log(r) + 1 - mp.log(r + mi) - (yi + r) / (r + mi)
        d2l_dr2 = mp.psi(1, yi + r) - mp.psi(1, r) + 1 / r - 1 / (r + mi) - (mi - yi) / (r + mi) ** 2
        s += -r * dl_dr
        h += r * dl_dr + r * r * d2l_dr2
    return float(s), float(h)


@pytest.mark.parametrize("alpha", [1e-9, 1e-7, 1e-5, 3e-5, 1e-4, 1e-3, 1e-2, 0.3, 30.0])
def test_score_precision(alpha):
    """No cancellation as alpha -> 0: the score keeps ~10 digits down to alpha = 1e-9."""
    genes = [3, 10, 25, 50]  # max counts 7 to 374
    rng = np.random.default_rng(0)
    Y = COUNTS["Y"][:, genes]
    mu = np.maximum(Y, 0.5) * np.exp(rng.normal(scale=0.2, size=Y.shape))
    X = COUNTS["X"]
    X_outer = (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)
    s, h = score_and_hessian(Y, mu, np.full(len(genes), alpha), X, X_outer, 0.0, np)
    ref = np.array([_reference_score(Y[:, j], mu[:, j], alpha) for j in range(len(genes))])
    np.testing.assert_allclose(s, ref[:, 0], rtol=1e-9)
    np.testing.assert_allclose(h, ref[:, 1], rtol=1e-9)


def test_cox_reid_derivatives_match_finite_differences():
    """The Cox-Reid part of the score and Hessian, against the adjusted log-likelihood that
    objective() returns, itself checked against log det(X^T W X) on a full-rank design."""
    from cuglm._dispersion import objective
    from cuglm._families import nb_loglik

    Y = COUNTS["Y"][:, REGULAR]
    mu = load_case("nb_fixed_glmgampoi")["Mu"][:, REGULAR]
    X = COUNTS["X"]
    X_outer = (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)

    def obj(alpha):
        return objective(Y, mu, alpha, X_outer, X.shape[1], 1.0, np)

    alpha = np.full(Y.shape[1], 0.4)
    B = np.einsum("ip,ig,iq->gpq", X, mu / (1 + alpha * mu), X)
    np.testing.assert_allclose(obj(alpha), nb_loglik(Y, mu, alpha, np) - 0.5 * np.linalg.slogdet(B)[1], rtol=1e-12)
    eps = 1e-4
    up, mid, down = obj(alpha * np.exp(eps)), obj(alpha), obj(alpha * np.exp(-eps))
    s, h = score_and_hessian(Y, mu, alpha, X, X_outer, 1.0, np)
    np.testing.assert_allclose(s, (up - down) / (2 * eps), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(h, (up - 2 * mid + down) / eps**2, rtol=1e-3, atol=1e-3)


def test_cox_reid_derivatives_with_a_silent_patient():
    """X^T W X singular to rounding (a patient whose cells have mu ~1e-15): the score is the
    derivative of objective() and the Hessian that of the score, and objective() differs from
    the adjusted likelihood without those cells and that coefficient by a constant in alpha."""
    from cuglm._dispersion import objective

    rng = np.random.default_rng(3)
    n, G = 400, 6
    pat = rng.integers(0, 3, n)
    X = np.column_stack([np.ones(n), rng.normal(size=n), pat == 1, pat == 2]).astype(float)
    mu = np.exp(rng.normal(scale=0.5, size=(n, G)) + 0.5)
    mu[pat == 2] *= np.exp(-35.0)
    Y = rng.poisson(mu).astype(float)
    keep = pat != 2

    def outer(Z):
        return (Z[:, :, None] * Z[:, None, :]).reshape(len(Z), -1)

    def obj(alpha):
        return objective(Y, mu, alpha, outer(X), 4, 1.0, np)

    def lim(alpha):
        return objective(Y[keep], mu[keep], alpha, outer(X[keep][:, :3]), 3, 1.0, np)

    gaps = [obj(np.full(G, a)) - lim(np.full(G, a)) for a in (0.0, 0.05, 0.5, 5.0)]
    np.testing.assert_allclose(gaps, np.broadcast_to(gaps[0], (4, G)), atol=1e-8)

    alpha = np.full(G, 0.3)
    eps = 1e-5
    s, h = score_and_hessian(Y, mu, alpha, X, outer(X), 1.0, np)
    fd = (obj(alpha * np.exp(eps)) - obj(alpha * np.exp(-eps))) / (2 * eps)
    np.testing.assert_allclose(s, fd, rtol=1e-6, atol=1e-6)
    s_up, _ = score_and_hessian(Y, mu, alpha * np.exp(eps), X, outer(X), 1.0, np)
    s_down, _ = score_and_hessian(Y, mu, alpha * np.exp(-eps), X, outer(X), 1.0, np)
    np.testing.assert_allclose(h, (s_up - s_down) / (2 * eps), rtol=1e-6, atol=1e-6)
