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

# cloglog: exp() is evaluated on eta capped here, so m = exp(eta) stays finite (R's mu.eta caps
# it at the same value). Below _CLOGLOG_SERIES, m / (1 - exp(-m)) is replaced by its series.
_CLOGLOG_ETA_MAX = 700.0
_CLOGLOG_SERIES = 1e-8
# Log link: exp() is evaluated on eta clipped so mu stays in [1e-50, 1e50], as in glmGamPoi.
_LOG_ETA_MIN = math.log(1e-50)
_LOG_ETA_MAX = math.log(1e50)


# alpha below this is Poisson: 1 / alpha overflows, and the NB terms differ from the Poisson
# ones by less than rounding long before.
_ALPHA_POISSON = 1e-300
# Corrections to the Poisson log-likelihood (nb_loglik): series below these values of
# alpha max(y, 1) and of x = alpha mu.
_Z_SERIES = 1e-2
_X_SERIES = 1e-3


def power_sums(y):
    """P_j = sum_{k=0}^{y-1} k^j for j = 1..6 (Faulhaber), as polynomials in m = y - 1."""
    m = y - 1.0
    m1 = m * (m + 1.0)
    p1 = m1 / 2.0
    p2 = m1 * (2.0 * m + 1.0) / 6.0
    p3 = p1 * p1
    p4 = p2 * (3.0 * m * m + 3.0 * m - 1.0) / 5.0
    p5 = m1 * m1 * (2.0 * m * m + 2.0 * m - 1.0) / 12.0
    p6 = p2 * (3.0 * m**4 + 6.0 * m**3 - 3.0 * m + 1.0) / 7.0
    return p1, p2, p3, p4, p5, p6


def _log_mu(mu, log_mu, xp):
    """(log mu, mu): from log_mu (eta, kept within +-700 so exp stays finite) when given."""
    if log_mu is None:
        return xp.log(mu), mu
    lm = xp.clip(log_mu, -700.0, 700.0)
    return lm, xp.exp(lm)


def nb_deviance(y, mu, alpha, xp, log_mu=None):
    """Sum over observations of the NB unit deviance; alpha = 0 gives the Poisson deviance.

    d = 2 [ y log(y/mu) - (y + 1/alpha) log((1 + alpha y) / (1 + alpha mu)) ]
    The second term is computed as (y + 1/alpha) * (log1p(alpha y) - log1p(alpha mu)), which keeps
    full relative precision as alpha -> 0 (it tends to y - mu). With log_mu (the linear
    predictor), mu is taken from it rather than from the clipped mean, so that the deviance
    keeps falling past mu = 1e50 and the fit does not stop on a flat stretch.
    """
    lm, mu = _log_mu(mu, log_mu, xp)
    a = alpha[None, :]
    poisson = a < _ALPHA_POISSON
    a_safe = xp.where(poisson, 1.0, a)
    log1p_amu = xp.logaddexp(0.0, xp.log(a_safe) + lm)  # log1p(alpha mu), without overflow
    nb_term = (y + 1.0 / a_safe) * (xp.log1p(a_safe * y) - log1p_amu)
    second = xp.where(poisson, y - mu, nb_term)
    safe_y = xp.where(y > 0, y, 1.0)
    unit = 2.0 * (xp.where(y > 0, y * (xp.log(safe_y) - lm), 0.0) - second)
    return xp.maximum(unit, 0.0).sum(axis=0)


def nb_loglik(y, mu, alpha, xp, log_mu=None):
    """Sum over observations of the NB log-likelihood; alpha = 0 gives the Poisson one.

    Where alpha max(y, 1) < 1e-2 and x = alpha mu < 1e-3, it is the Poisson log-likelihood
    plus a correction that vanishes with alpha,
        sum_{k<y} log1p(k alpha)  -  y log1p(x)  +  mu - log1p(x) / alpha,
    each term O(alpha) and summed as power series, so that a small alpha is compared with
    alpha = 0 without rounding noise. Elsewhere, with r = 1/alpha,
        -log(y) - betaln(y, r)  -  r log1p(x)  -  y log1p(1/x),
    where the binomial coefficient avoids the cancellation in lgamma(y + r) - lgamma(r).
    log_mu as in nb_deviance.
    """
    sc = special(xp)
    lm, mu = _log_mu(mu, log_mu, xp)
    y_pos = y > 0
    pois = xp.where(y_pos, y * lm, 0.0) - mu - sc.gammaln(y + 1.0)
    a = alpha[None, :]
    poisson = a < _ALPHA_POISSON
    a = xp.where(poisson, 1.0, a)
    t = xp.log(a) + lm  # log(x)
    log1p_x = xp.logaddexp(0.0, t)
    x = xp.exp(xp.minimum(t, 700.0))
    series = (a * xp.maximum(y, 1.0) < _Z_SERIES) & (x < _X_SERIES)

    # Series: sum_{k<y} log1p(k alpha) = sum_j (-1)^(j+1) alpha^j P_j(y) / j, and
    # mu - log1p(x) / alpha = mu (x/2 - x^2/3 + x^3/4 - ...).
    ap = xp.where(series, a, 0.0)
    xs = xp.where(series, x, 0.0)
    s = xp.zeros_like(lm)
    a_pow = ap
    for j, pj in enumerate(power_sums(y), start=1):
        s = s + (1.0 if j % 2 else -1.0) * a_pow * pj / j
        a_pow = a_pow * ap
    b = mu * xs * (0.5 + xs * (-1.0 / 3.0 + xs * (0.25 + xs * (-0.2 + xs / 6.0))))
    near_poisson = pois + s - xp.where(y_pos, y * xp.log1p(xs), 0.0) + b

    r = 1.0 / xp.where(series, 1.0, a)
    y_safe = xp.where(y_pos, y, 1.0)
    log_binom = xp.where(y_pos, -xp.log(y_safe) - sc.betaln(y_safe, r), 0.0)
    # y log(x / (1 + x)) = -y log1p(1/x) = -y softplus(-log x)
    direct = log_binom - r * log1p_x - xp.where(y_pos, y * xp.logaddexp(0.0, -t), 0.0)

    return xp.where(poisson, pois, xp.where(series, near_poisson, direct)).sum(axis=0)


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

    def flat_eta(self, y, offset):
        """log of each feature's rate sum(y) / sum(exp(offset)): the start at which every
        observation sits at the feature's mean (see _solvers.initial_coef)."""
        xp = self.xp
        # Not floored: it is a coefficient, which a large offset can take far below log(1e-50).
        return xp.log(xp.maximum(y.sum(axis=0), 1e-300)) - special(xp).logsumexp(offset, axis=0)

    def mean(self, eta):
        return self.xp.exp(self.xp.clip(eta, _LOG_ETA_MIN, _LOG_ETA_MAX))

    def weights_and_resid(self, y, eta, mu):
        denom = 1.0 + self.alpha[None, :] * mu
        return mu / denom, (y - mu) / denom

    def deviance(self, y, eta, mu):
        return nb_deviance(y, mu, self.alpha, self.xp, log_mu=eta)

    def loglik(self, y, eta, mu):
        return nb_loglik(y, mu, self.alpha, self.xp, log_mu=eta)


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

    def flat_eta(self, y, offset):
        return None  # init_eta is already each feature's rate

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

    def _terms(self, eta):
        """Per observation: P(y = 1), the Fisher weight, the score coefficients for y = 0 and
        y = 1 (d loglik / d eta) and -log P(y = 0), -log P(y = 1).

        The exact Bernoulli likelihood, without R's clipping of p into [eps, 1 - eps]. Clipping
        makes the log-likelihood flat for a cell deep in a saturated tail (a y = 0 cell with a
        large offset, say) while its score stays non-zero, so a fit could stop at a wrong point.
        The exact likelihood is concave in eta for both links. The fitted coefficients agree
        with R's (R's iterations also use the unclipped score); the deviance differs from R's
        only in cells beyond the clipping point that the fit gets wrong (y = 0 at p > 1 - eps,
        y = 1 at p < eps), where R counts -2 log(eps) = 72.1 and cuglm the exact value.

        logit, t = exp(-|eta|), r = 1 / (1 + t): p = 1 / (1 + exp(-eta)), w = p (1 - p) = t r^2,
        scores -p and 1 - p (each written as r or t r, so neither cancels in its tail),
        -log P(y = 0) = max(eta, 0) + log1p(t), -log P(y = 1) the mirror.
        cloglog, m = exp(eta): p = 1 - exp(-m), -log P(y = 0) = m, -log P(y = 1) = log(r) - eta
        with r = m / p, scores -m and exp(-m) r, w = m exp(-m) r. Every term is finite for
        every finite eta: r -> 1 as m -> 0 and the weight -> 0 as m -> inf.
        """
        xp = self.xp
        if self.link == "logit":
            t = xp.exp(-xp.abs(eta))
            r = 1.0 / (1.0 + t)
            p = xp.where(eta >= 0, r, t * r)
            l1 = xp.log1p(t)
            nlq = xp.maximum(eta, 0.0) + l1
            nlp = xp.maximum(-eta, 0.0) + l1
            return p, t * r * r, -p, xp.where(eta >= 0, t * r, r), nlq, nlp
        e = xp.minimum(eta, _CLOGLOG_ETA_MAX)
        m = xp.exp(e)
        em = xp.expm1(-m)  # -P(y = 1)
        q = xp.where(m < 0.5, 1.0 + em, xp.exp(-m))  # P(y = 0), as the GPU kernel computes it
        small = m < _CLOGLOG_SERIES
        r = xp.where(small, 1.0 + 0.5 * m, m / -xp.where(small, -1.0, em))
        return -em, m * q * r, -m, q * r, m, xp.log(r) - e

    def mean(self, eta):
        return self._terms(eta)[0]

    def weights_and_resid(self, y, eta, p):
        """Fisher weight and score coefficient (y - p) d / v, d = dp/deta, v = p (1 - p)."""
        _, w, s0, s1, _, _ = self._terms(eta)
        return w, self.xp.where(y > 0, s1, s0)

    def deviance(self, y, eta, p):
        _, _, _, _, nlq, nlp = self._terms(eta)
        return 2.0 * self.xp.where(y > 0, nlp, nlq).sum(axis=0)

    def loglik(self, y, eta, p):
        return -0.5 * self.deviance(y, eta, p)
