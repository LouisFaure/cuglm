"""Families for Fisher scoring, vectorised over (observations, features).

A family maps the linear predictor eta (n_obs, n_features) to the mean, the IRLS weights
w = (dmu/deta)^2 / V(mu) and the working score residual (y - mu) (dmu/deta) / V(mu), so that
score = X^T r and Fisher information = X^T diag(w) X.

Per-feature parameters (the NB alpha) broadcast along the last axis and are subset with
family.take(idx) when features drop out of the batch.
"""

from __future__ import annotations

import math

from ._backend import special

FAMILIES = ("gaussian", "poisson", "nb", "binomial")
LINKS = {"binomial": ("logit", "cloglog")}

# R's binomial()$linkinv thresholds eta at +-30 and keeps mu in [eps, 1 - eps].
_EPS = 2.220446049250313e-16
_LOGIT_ETA = 30.0
_CLOGLOG_ETA_MAX = 700.0  # R's cloglog mu.eta caps eta here
# Log link: exp() is evaluated on eta clipped so mu stays in [1e-50, 1e50], as in glmGamPoi.
_LOG_ETA_MIN = math.log(1e-50)
_LOG_ETA_MAX = math.log(1e50)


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
    """Fisher weights for the NB log link: w = mu / (1 + alpha mu)."""
    return mu / (1.0 + alpha[None, :] * mu)


class NegativeBinomial:
    """Log link, Var = mu + alpha mu^2 with alpha fixed per feature; alpha = 0 is Poisson."""

    bounded = False

    def __init__(self, alpha, xp):
        self.alpha = alpha
        self.xp = xp

    def take(self, idx):
        return NegativeBinomial(self.alpha[idx], self.xp)

    def init_eta(self, y):
        return self.xp.log(y + 0.5)

    def mean(self, eta):
        return self.xp.exp(self.xp.clip(eta, _LOG_ETA_MIN, _LOG_ETA_MAX))

    def weights_and_resid(self, y, eta, mu):
        denom = 1.0 + self.alpha[None, :] * mu
        return mu / denom, (y - mu) / denom

    def deviance(self, y, eta, mu):
        return nb_deviance(y, mu, self.alpha, self.xp)

    def loglik(self, y, eta, mu):
        return nb_loglik(y, mu, self.alpha, self.xp)


class Binomial:
    """Bernoulli response y in {0, 1}, logit or complementary log-log link.

    cloglog: P(y = 1) = 1 - exp(-exp(eta)). If y = [count > 0] with count ~ Poisson(exp(eta)),
    this is the exact model, and log(size factors) enters as an offset as for counts.
    """

    bounded = True  # y <= 1

    def __init__(self, link, xp):
        if link not in LINKS["binomial"]:
            raise ValueError(f"binomial link must be one of {LINKS['binomial']}, got {link!r}")
        self.link = link
        self.xp = xp

    def take(self, idx):
        return self

    def link_fn(self, p):
        xp = self.xp
        return xp.log(p / (1.0 - p)) if self.link == "logit" else xp.log(-xp.log1p(-p))

    def init_eta(self, y):
        """Each feature's observed rate, kept 1 / (2n) inside (0, 1).

        Unlike R's mustart, (y + 0.5) / 2, which starts every cell at P = 0.25 or 0.75, this
        starts sparse features close to their fitted rates and saves iterations.
        """
        n = y.shape[0]
        rate = self.xp.clip(y.mean(axis=0, keepdims=True), 0.5 / n, 1.0 - 0.5 / n)
        return self.xp.broadcast_to(self.link_fn(rate), y.shape)

    def mean(self, eta):
        xp = self.xp
        if self.link == "logit":
            e = xp.clip(eta, -_LOGIT_ETA, _LOGIT_ETA)
            return 1.0 / (1.0 + xp.exp(-e))
        return xp.clip(-xp.expm1(-xp.exp(xp.minimum(eta, _CLOGLOG_ETA_MAX))), _EPS, 1.0 - _EPS)

    def weights_and_resid(self, y, eta, p):
        """w = d^2 / v and (y - p) d / v, with d = dp/deta and v = p (1 - p).

        cloglog: d = m exp(-m) with m = exp(eta), so d / v = m / p, computed that way to avoid
        the cancellation in 1 - p as p -> 1. d is floored at eps as in R (eta capped at 700).
        """
        xp = self.xp
        if self.link == "logit":
            v = p * (1.0 - p)
            d = xp.maximum(v, _EPS)
            dv = d / v
        else:
            m = xp.exp(xp.minimum(eta, _CLOGLOG_ETA_MAX))
            d = xp.maximum(m * xp.exp(-m), _EPS)
            dv = m / p
        return d * dv, (y - p) * dv

    def _log_p_and_log_q(self, eta, p):
        """log P(y = 1) and log P(y = 0), accurate in both tails."""
        xp = self.xp
        if self.link == "logit":
            e = xp.clip(eta, -_LOGIT_ETA, _LOGIT_ETA)
            return -xp.logaddexp(0.0, -e), -xp.logaddexp(0.0, e)
        return xp.log(p), xp.log1p(-p)

    def deviance(self, y, eta, p):
        lp, lq = self._log_p_and_log_q(eta, p)
        return (-2.0 * (y * lp + (1.0 - y) * lq)).sum(axis=0)

    def loglik(self, y, eta, p):
        return -0.5 * self.deviance(y, eta, p)
