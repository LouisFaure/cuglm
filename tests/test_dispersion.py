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


@pytest.mark.parametrize("p", [1, 5, 16])
def test_make_x_outer_batched_xtwx_matches_full(p, device):
    """Upper-triangle make_x_outer + _batched_xtwx matches full (n, p*p) and explicit X^T W X."""
    from cuglm._backend import asarray, get_xp, to_numpy
    from cuglm._solvers import _batched_xtwx, make_x_outer

    xp = get_xp(device)
    rng = np.random.default_rng(10 + p)
    n, G = 80, 9
    X = rng.normal(size=(n, p))
    w = rng.exponential(size=(n, G))

    Xd = asarray(X, xp)
    wd = asarray(w, xp)
    H_triu = to_numpy(_batched_xtwx(make_x_outer(Xd, xp), wd, p))
    X_full = asarray((X[:, :, None] * X[:, None, :]).reshape(n, p * p), xp)
    H_full = to_numpy(_batched_xtwx(X_full, wd, p))
    H_ref = np.einsum("ip,ig,iq->gpq", X, w, X)

    np.testing.assert_array_equal(H_triu, H_triu.swapaxes(1, 2))
    np.testing.assert_allclose(H_triu, H_full, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(H_triu, H_ref, rtol=1e-13, atol=1e-13)

    H_empty = to_numpy(_batched_xtwx(make_x_outer(Xd, xp), asarray(w[:, :0], xp), p))
    assert H_empty.shape == (0, p, p)
    H_empty_full = to_numpy(_batched_xtwx(X_full, asarray(w[:, :0], xp), p))
    assert H_empty_full.shape == (0, p, p)

    with pytest.raises(ValueError, match="lookup"):
        _batched_xtwx(make_x_outer(Xd, xp), wd, p + 1)


def test_cr_fast_path_matches_restricted_path(device):
    """Cox-Reid fast path (full.all()) matches the restricted V^T A V path, and mixed batches
    with full-rank, silent-patient, zero-mu, and non-finite-mu features match independent
    per-feature evaluation."""
    from cuglm._backend import asarray, get_xp, to_numpy
    from cuglm._dispersion import _cr_basis, _slice_basis, objective
    from cuglm._solvers import make_x_outer

    xp = get_xp(device)
    rng = np.random.default_rng(42)
    n, p = 300, 4
    pat = rng.integers(0, 3, n)
    X = np.column_stack([np.ones(n), rng.normal(size=n), pat == 1, pat == 2]).astype(float)
    mu_full = np.exp(rng.normal(scale=0.5, size=(n, 5)) + 0.5)
    Y_full = rng.poisson(mu_full).astype(float)
    alpha_full = np.array([0.05, 0.2, 0.8, 3.0, 0.5])

    Xd = asarray(X, xp)
    X_outer = make_x_outer(Xd, xp)
    Y_fd, mu_fd, a_fd = asarray(Y_full, xp), asarray(mu_full, xp), asarray(alpha_full, xp)

    # Full-rank batch: p = 4 and p = 1.
    for cols in (slice(None), slice(0, 1)):
        Xc = Xd[:, cols]
        pc = Xc.shape[1]
        Xoc = make_x_outer(Xc, xp)
        basis = _cr_basis(Xoc, mu_fd, pc, xp)
        V, keep, ok, full = basis
        assert bool(full.all())
        forced_projected = (V, keep, ok, xp.zeros_like(full))

        s_fast, h_fast = score_and_hessian(Y_fd, mu_fd, a_fd, Xc, Xoc, 1.0, xp, basis=basis)
        s_proj, h_proj = score_and_hessian(Y_fd, mu_fd, a_fd, Xc, Xoc, 1.0, xp, basis=forced_projected)
        o_fast = objective(Y_fd, mu_fd, a_fd, Xoc, pc, 1.0, xp, basis=basis)
        o_proj = objective(Y_fd, mu_fd, a_fd, Xoc, pc, 1.0, xp, basis=forced_projected)

        np.testing.assert_allclose(to_numpy(s_fast), to_numpy(s_proj), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(to_numpy(h_fast), to_numpy(h_proj), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(to_numpy(o_fast), to_numpy(o_proj), rtol=1e-12, atol=1e-12)

    # Mixed batch: [full, silent patient, full, zero mu (finite B0), inf mu (non-finite B0)]
    mu_mix = mu_full.copy()
    mu_mix[pat == 2, 1] *= np.exp(-35.0)
    mu_mix[:, 3] = 0.0
    mu_mix[0, 4] = np.inf
    Y_mix = Y_full.copy()
    Y_mix[:, 3] = 0.0
    Y_md, mu_md = asarray(Y_mix, xp), asarray(mu_mix, xp)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mix_basis = _cr_basis(X_outer, mu_md, p, xp)
        assert to_numpy(mix_basis[3]).tolist() == [True, False, True, False, False]
        assert to_numpy(mix_basis[2]).tolist() == [True, True, True, False, False]
        assert not to_numpy(mix_basis[1])[4].any()

        s_mix, h_mix = score_and_hessian(Y_md, mu_md, a_fd, Xd, X_outer, 1.0, xp, basis=mix_basis)
        s_nob, h_nob = score_and_hessian(Y_md, mu_md, a_fd, Xd, X_outer, 1.0, xp)
        o_mix = objective(Y_md, mu_md, a_fd, X_outer, p, 1.0, xp, basis=mix_basis)
        o_nob = objective(Y_md, mu_md, a_fd, X_outer, p, 1.0, xp)

    s_np, h_np, o_np = to_numpy(s_mix), to_numpy(h_mix), to_numpy(o_mix)
    np.testing.assert_allclose(s_np, to_numpy(s_nob), rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(h_np, to_numpy(h_nob), rtol=1e-13, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(o_np, to_numpy(o_nob), rtol=1e-13, atol=1e-13, equal_nan=True)
    for bad_col in (3, 4):
        assert np.isnan(s_np[bad_col]) and np.isnan(h_np[bad_col]) and np.isneginf(o_np[bad_col])

    # Independent per-feature evaluation (both basis=None and _slice_basis) matches the mixed batch.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for g in range(5):
            idx = xp.asarray([g])
            for b in (None, _slice_basis(mix_basis, idx)):
                sg, hg = score_and_hessian(Y_md[:, idx], mu_md[:, idx], a_fd[idx], Xd, X_outer, 1.0, xp, basis=b)
                og = objective(Y_md[:, idx], mu_md[:, idx], a_fd[idx], X_outer, p, 1.0, xp, basis=b)
                np.testing.assert_allclose(to_numpy(sg)[0], s_np[g], rtol=1e-12, atol=1e-12, equal_nan=True)
                np.testing.assert_allclose(to_numpy(hg)[0], h_np[g], rtol=1e-12, atol=1e-12, equal_nan=True)
                np.testing.assert_allclose(to_numpy(og)[0], o_np[g], rtol=1e-12, atol=1e-12, equal_nan=True)


def test_to_x_basis_mixed_batch_matches_cpu(device):
    """Device-side _to_x_basis blanks only unidentified rows/cols in a mixed batch."""
    from cuglm._backend import asarray, get_xp, to_numpy
    from cuglm._fit import _to_x_basis

    xp = get_xp(device)
    rng = np.random.default_rng(7)
    p = 4
    X = rng.normal(size=(50, p))
    _, R = np.linalg.qr(X)
    R_inv = np.linalg.inv(R)

    coef = rng.normal(size=(3, p))
    coef[2] = np.nan
    A = rng.normal(size=(3, p, p))
    cov = np.einsum("gik,gjk->gij", A, A)
    cov[2] = np.nan

    # Feature 0: regular (zero null). Feature 1: null direction aligned with X column 3.
    # Feature 2: degenerate (all-NaN cov, zero null).
    null = np.zeros((3, p, p))
    e3_in_q = R @ np.array([0.0, 0.0, 0.0, 1.0])
    null[1, :, 0] = e3_in_q / np.linalg.norm(e3_in_q)

    res_cpu = _to_x_basis({"coef": coef.copy(), "cov": cov.copy(), "null": null.copy()}, R_inv, np)
    res_dev = _to_x_basis(
        {"coef": asarray(coef, xp), "cov": asarray(cov, xp), "null": asarray(null, xp)}, asarray(R_inv, xp), xp
    )

    assert "null" not in res_dev
    cov_dev = to_numpy(res_dev["cov"])
    np.testing.assert_allclose(to_numpy(res_dev["coef"]), res_cpu["coef"], rtol=1e-13, equal_nan=True)
    np.testing.assert_allclose(cov_dev, res_cpu["cov"], rtol=1e-13, equal_nan=True)
    assert np.isfinite(cov_dev[0]).all()
    assert np.isfinite(cov_dev[1, :3, :3]).all()
    assert np.isnan(cov_dev[1, 3, :]).all() and np.isnan(cov_dev[1, :, 3]).all()
    assert np.isnan(cov_dev[2]).all()
