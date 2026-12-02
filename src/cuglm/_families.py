"""Unit deviance and log-likelihood of each family, vectorised over (observations, features).

All functions take arrays shaped (n_obs, n_features) for y and mu, and a per-feature
overdispersion alpha shaped (n_features,) that broadcasts along the last axis.
"""

from __future__ import annotations

from ._backend import special

FAMILIES = ("gaussian", "poisson", "nb")


def _y_log_y_over_mu(y, mu, xp):
    """y * log(y / mu), with 0 * log(0) = 0."""
    safe_y = xp.where(y > 0, y, 1.0)
    return xp.where(y > 0, y * (xp.log(safe_y) - xp.log(mu)), 0.0)


def nb_deviance(y, mu, alpha, xp):
    """Sum over observations of the NB unit deviance; alpha = 0 gives the Poisson deviance.

    d = 2 [ y log(y/mu) - (y + 1/alpha) log((1 + alpha y) / (1 + alpha mu)) ]
    The second term is computed as (y + 1/alpha) * (log1p(alpha y) - log1p(alpha mu)), which keeps
    full relative precision as alpha -> 0 (it tends to y - mu).
    """
    a = alpha[None, :]
    poisson = a == 0
    a_safe = xp.where(poisson, 1.0, a)
    nb_term = (y + 1.0 / a_safe) * (xp.log1p(a_safe * y) - xp.log1p(a_safe * mu))
    second = xp.where(poisson, y - mu, nb_term)
    unit = 2.0 * (_y_log_y_over_mu(y, mu, xp) - second)
    return xp.maximum(unit, 0.0).sum(axis=0)


def nb_loglik(y, mu, alpha, xp):
    """Sum over observations of the NB log-likelihood; alpha = 0 gives the Poisson one.

    log C(y + r - 1, y) is written as -log(y) - betaln(y, r) for y >= 1 (r = 1/alpha), which
    avoids the cancellation in lgamma(y + r) - lgamma(r) when r is large.
    """
    sc = special(xp)
    a = alpha[None, :]
    poisson = a == 0
    a_safe = xp.where(poisson, 1.0, a)
    r = 1.0 / a_safe
    y_pos = y > 0
    y_safe = xp.where(y_pos, y, 1.0)
    log_binom = xp.where(y_pos, -xp.log(y_safe) - sc.betaln(y_safe, r), 0.0)
    # r log(r / (r + mu)) = -r log1p(alpha mu);  y log(mu / (r + mu)) = y [log(alpha mu) - log1p(alpha mu)]
    l1p = xp.log1p(a_safe * mu)
    nb = log_binom - r * l1p + xp.where(y_pos, y * (xp.log(a_safe * mu) - l1p), 0.0)
    pois = xp.where(y_pos, y * xp.log(mu), 0.0) - mu - sc.gammaln(y + 1.0)
    return xp.where(poisson, pois, nb).sum(axis=0)


def irls_weights(mu, alpha):
    """Fisher weights for the log link: w = mu / (1 + alpha mu)."""
    return mu / (1.0 + alpha[None, :] * mu)
