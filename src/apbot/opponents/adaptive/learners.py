"""Online learners for the adaptive opponents (docs/adaptive-opponents-tdd.md §4, §6, §9).

Pure and unit-tested (tests/test_adaptive.py); nothing here knows about poker beyond the bid model's
support (bids are >= 0).

Recursive least squares with a forgetting factor [Canonical: Haykin, *Adaptive Filter Theory*; the
recursion as on Wikipedia, "Recursive least squares filter"]
    k_t = S_{t-1} phi_t / (lambda + phi_t' S_{t-1} phi_t)
    theta_t = theta_{t-1} + k_t (y_t - theta_{t-1}' phi_t)
    S_t = (S_{t-1} - k_t phi_t' S_{t-1}) / lambda,          S_0 = 10^3 I, theta_0 = 0.
theta_t minimizes sum_i lambda^(t-i) (y_i - theta' phi_i)^2 (+ a ridge term that decays like
lambda^t), so after a parameter shift the estimate is a weighted mix of the two regimes and the old
regime's share n hands later is about lambda^n [Derived from the weighted-LS form; 0.99^150 = 0.22].

Covariance windup guard [Heuristic; a standard RLS safeguard]. In a direction the features never
excite (a flag that stays 0, or the won-share feature when it stays constant and so is collinear
with the intercept), S grows like lambda^-t, and the first observation that does excite it gets a
huge gain. After each update the eigenvalues of S are clipped at their initial value s0. This
bounds only those unexcited directions; excited directions have eigenvalues far below s0 and keep
the exact recursion. (Rescaling all of S to a fixed trace was rejected: it slows forgetting in
the excited directions too.)

Bid model [Heuristic: log-normal]
    y = log(1 + X) ~ N(theta' phi, sigma^2),  F_phi(x) = Phi((log(1 + x) - theta' phi) / sigma), x >= 0.
Bids can't be negative, so the model's mass below 0 is an atom at 0 (X+ = max(X, 0)). The partial
expectation used by the sniper's EV has a closed form [Derived: complete the square in the normal
integral], with c = log(1 + b):
    E[X+ 1{X+ <= b}] = e^(m + s^2/2) [Phi((c - m - s^2)/s) - Phi((-m - s^2)/s)]
                       - [Phi((c - m)/s) - Phi(-m/s)].
sigma^2 is an exponentially weighted mean (same lambda) of the squared a-priori prediction errors,
started after 2 x dim observations (before that, theta is still being identified from too few
points, and its errors say nothing about the bidder's noise) from a weak prior of sigma0^2.

Out-of-sample fit (TDD §4: "report R^2"). Each prediction is made before its observation is used
(prequential evaluation), so every error is out of sample. Two scores are kept after a burn-in:
``r2`` = 1 - SSE / sum (y - y_bar)^2, the usual predictive R^2 over the scored hands; and
``r2_vs_marginal`` = 1 - SSE / SSE of an exponentially weighted running mean of past y, i.e. the
gain over a marginal model that also forgets. The law-of-total-variance argument in TDD §4 is about
the first; the second is the operational one ("does conditioning on phi beat ignoring it?").

Decayed Beta-Binomial counts [Canonical: Beta-Binomial conjugacy; decay as in opponents/model.py]
    phi ~ Beta(1 + F, 1 + N - F), F <- gamma F + 1{event}, N <- gamma N + 1, gamma = 2^(-1/H) per hand.
Quantiles are the exact regularized incomplete beta inverse (scipy.special.betaincinv).

EXP3 [Canonical: Auer, Cesa-Bianchi, Freund & Schapire 2002, Fig. 1, Thm. 3.1, Cor. 3.2], rewards in [0, 1]:
    p_k = (1 - gamma) w_k / sum_j w_j + gamma / K,   x_hat_k = x / p_k on the played arm (0 elsewhere),
    w_k <- w_k exp(gamma x_hat_k / K).
Cor. 3.2: for g >= G_max and gamma = min{1, sqrt(K ln K / ((e - 1) g))},
    G_max - E[G_EXP3] <= 2 sqrt(e - 1) sqrt(g K ln K).
Weights are kept as logs, so a long persistent series can't overflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

# ---------------------------------------------------------------------- recursive least squares


class RLS:
    def __init__(self, dim: int, forget: float = 0.99, s0: float = 1e3) -> None:
        if not 0 < forget <= 1:
            raise ValueError("forgetting factor must be in (0, 1]")
        self.dim, self.forget, self.s0 = dim, forget, s0
        self.theta = np.zeros(dim)
        self.S = s0 * np.eye(dim)
        self.n = 0

    def predict(self, phi: np.ndarray) -> float:
        return float(self.theta @ phi)

    def update(self, phi: np.ndarray, y: float) -> float:
        """One RLS step; returns the a-priori error y - theta_{t-1}' phi."""
        phi = np.asarray(phi, float)
        s_phi = self.S @ phi
        k = s_phi / (self.forget + phi @ s_phi)
        err = float(y - self.theta @ phi)
        self.theta = self.theta + k * err
        S = (self.S - np.outer(k, s_phi)) / self.forget
        S = 0.5 * (S + S.T)
        ev, vec = np.linalg.eigh(S)
        if ev.max() > self.s0:  # windup guard (module docstring)
            S = (vec * np.minimum(ev, self.s0)) @ vec.T
        self.S = S
        self.n += 1
        return err


# ---------------------------------------------------------------------- log-normal bid model


def lognormal_cdf(b: np.ndarray | float, m: float, s: float) -> np.ndarray:
    """F(b) = P(X+ <= b) for b >= 0 (includes the atom at 0)."""
    return ndtr((np.log1p(np.maximum(b, 0.0)) - m) / s)


def lognormal_partial_mean(b: np.ndarray | float, m: float, s: float) -> np.ndarray:
    """E[X+ 1{X+ <= b}] (module docstring)."""
    c = np.log1p(np.maximum(b, 0.0))
    s2 = s * s
    upper = ndtr((c - m - s2) / s) - ndtr((-m - s2) / s)
    return math.exp(m + 0.5 * s2) * upper - (ndtr((c - m) / s) - ndtr(-m / s))


def lognormal_quantile(q: float, m: float, s: float) -> float:
    """F^-1(q): the bid below which a share q of the predicted bids fall (0 if that is the atom)."""
    return max(math.expm1(m + s * float(ndtri(q))), 0.0)


@dataclass
class RLSBidModel:
    """log(1 + bid) ~ N(theta' phi, sigma^2), learned online (module docstring)."""

    dim: int
    forget: float = 0.99
    s0: float = 1e3
    sigma0: float = 1.0
    sigma_floor: float = 0.05
    r2_burn_in: int = 30
    rls: RLS = field(init=False)
    _var_num: float = field(init=False)
    _var_den: float = field(init=False)
    _sse: float = 0.0
    _sse_marg: float = 0.0
    _sy: float = 0.0
    _syy: float = 0.0
    _n_scored: int = 0
    _marg_num: float = 0.0
    _marg_den: float = 0.0

    PRIOR_WEIGHT = 2.0  # pseudo-observations of sigma0^2 in the residual variance

    def __post_init__(self) -> None:
        self.rls = RLS(self.dim, self.forget, self.s0)
        self._var_num, self._var_den = self.PRIOR_WEIGHT * self.sigma0**2, self.PRIOR_WEIGHT

    @property
    def n(self) -> int:
        return self.rls.n

    @property
    def theta(self) -> np.ndarray:
        return self.rls.theta

    @property
    def sigma(self) -> float:
        return max(math.sqrt(self._var_num / self._var_den), self.sigma_floor)

    def predict(self, phi: np.ndarray) -> tuple[float, float]:
        """(mean, sd) of log(1 + bid). The mean is clipped to [-5, log(1 + 10^4)] so a wild estimate
        early on can't overflow exp() (a 400-chip stack bounds real bids at log 401 = 6.0)."""
        return float(np.clip(self.rls.predict(phi), -5.0, 9.2)), self.sigma

    def update(self, phi: np.ndarray, bid: float) -> float:
        y = math.log1p(max(bid, 0.0))
        if self.rls.n >= self.r2_burn_in:  # score the out-of-sample prediction before learning
            pred = self.rls.predict(phi)
            marg = self._marg_num / self._marg_den if self._marg_den > 0 else pred
            self._sse += (y - pred) ** 2
            self._sse_marg += (y - marg) ** 2
            self._sy += y
            self._syy += y * y
            self._n_scored += 1
        err = self.rls.update(phi, y)
        if self.rls.n > 2 * self.dim:
            self._var_num = self.forget * self._var_num + err * err
            self._var_den = self.forget * self._var_den + 1.0
        self._marg_num = self.forget * self._marg_num + y
        self._marg_den = self.forget * self._marg_den + 1.0
        return err

    @property
    def n_scored(self) -> int:
        return self._n_scored

    @property
    def r2(self) -> float:
        """Predictive R^2 over the scored hands (nan before two scored hands or with constant y)."""
        if self._n_scored < 2:
            return float("nan")
        ss_tot = self._syy - self._sy**2 / self._n_scored
        return 1.0 - self._sse / ss_tot if ss_tot > 1e-12 else float("nan")

    @property
    def r2_vs_marginal(self) -> float:
        if self._n_scored < 2 or self._sse_marg <= 1e-12:
            return float("nan")
        return 1.0 - self._sse / self._sse_marg


# ---------------------------------------------------------------------- decayed Beta counts


@dataclass
class BetaCounter:
    halflife: float = 150.0
    events: float = 0.0  # decayed count of events (F)
    n: float = 0.0  # decayed count of trials (N)

    def observe(self, event: bool) -> None:
        self.events += float(event)
        self.n += 1.0

    def decay(self) -> None:
        g = 2.0 ** (-1.0 / self.halflife)
        self.events *= g
        self.n *= g

    @property
    def mean(self) -> float:
        return (1.0 + self.events) / (2.0 + self.n)

    def quantile(self, q: float) -> float:
        return float(betaincinv(1.0 + self.events, 1.0 + self.n - self.events, q))


# ---------------------------------------------------------------------- EXP3


class Exp3:
    def __init__(self, k: int, gamma: float) -> None:
        if k < 2 or not 0 < gamma <= 1:
            raise ValueError("need K >= 2 and gamma in (0, 1]")
        self.k, self.gamma = k, gamma
        self.log_w = np.zeros(k)
        self.t = 0

    @staticmethod
    def default_gamma(k: int, g: float) -> float:
        """Cor. 3.2's choice for a reward bound g >= G_max (e.g. g = number of rounds)."""
        return min(1.0, math.sqrt(k * math.log(k) / ((math.e - 1.0) * g)))

    @staticmethod
    def regret_bound(k: int, g: float) -> float:
        """Cor. 3.2: 2 sqrt(e - 1) sqrt(g K ln K) (vacuous when it exceeds g)."""
        return 2.0 * math.sqrt(math.e - 1.0) * math.sqrt(g * k * math.log(k))

    def probs(self) -> np.ndarray:
        w = np.exp(self.log_w - self.log_w.max())
        return (1.0 - self.gamma) * w / w.sum() + self.gamma / self.k

    def draw(self, rng: np.random.Generator) -> int:
        return int(rng.choice(self.k, p=self.probs()))

    def update(self, arm: int, reward: float) -> None:
        if not 0.0 <= reward <= 1.0:
            raise ValueError(f"EXP3 rewards must be in [0, 1], got {reward}")
        x_hat = reward / self.probs()[arm]
        self.log_w[arm] += self.gamma * x_hat / self.k
        self.t += 1
