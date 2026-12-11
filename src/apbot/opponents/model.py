"""Online opponent model (strategy TDD §13). Updated after every hand, from every hand.

Action rates (§13.1) [Canonical: Beta-Binomial conjugacy]
    p_k ~ Beta(1 + a_k, 1 + b_k), with a_k <- gamma a_k + 1{event}, b_k <- gamma b_k + 1{no event},
    gamma = 2^(-1/H) applied once per hand (H = 150 hands). Mean (1 + a)/(2 + a + b); the effective
    number of observations is n_eff = a + b.

Change detection (§13.5) [Canonical two-proportion z-test, used as a heuristic trigger]
    Each key statistic also keeps a short (H=30) and a long (H=300) window.
    z = (p_s - p_l) / sqrt(p_l (1 - p_l) / n_s); |z| > 3 -> halve lambda and reset the long window
    (and the decision window) to the short window's counts. A minimum short-window count guards
    against triggering on a handful of observations [Heuristic guard, documented in params].

Bid distribution F (§13.2) [Canonical: Kaplan-Meier, 1958], on X / P (bid over pot)
    S(t) = prod_{t_j <= t} (1 - d_j / Y_j), with observation weights gamma^age in d_j (weighted events
    at t_j) and Y_j (weighted count at risk, time >= t_j). Right-censored observations (a lower bound
    only) leave the risk set without an event. In MIT 2024 both bids are revealed after every auction
    (engine.py:422), so every observation is exact and KM reduces to the weighted empirical CDF; the
    censoring path exists because the TDD specifies it and is tested on synthetic data.

Bid space [Heuristic model selection; deviation from TDD §13.2, which always uses X / P]: F is
estimated either on X / P or on X in chips, whichever has the smaller weighted variance of the log
bid (log(X + 1) - log P vs. log(X + 1)); ties go to X / P. Normalizing by pot pools bids across pot
sizes for a pot-proportional bidder, but it misreads a fixed-chip bidder: 100-chip bids at pots 4
and 12 become ratios 25 and 8.3, which at pot 12 imply a bid of 300 that never happens, and the best
response then bids 299 "to make them pay" and wins at 100 instead.

Showdown calibration (§13.3): fits (beta, s) of log(X + 1) ~ N(log(beta b*_o(h) + 1), s^2) from
showdowns that followed an auction. The opponent's pre-auction hole cards are ``opp_hole[:2]``: the
engine appends the auction card last (engine.py:171-181). Showdown hands are a biased sample (folded
hands are never seen) [Canonical problem: missing not at random], so the fit is rough.
Fallback (TDD §19: "if calibration fails, update on the auction outcome only"): the fit is compared
with a hand-independent model (log X ~ N(mean, var)) by R^2 = 1 - mse / var(log(X + 1)). If the hand
explains less than ``calib_r2_min`` of the variance, or the bids don't vary at all (a fixed bidder),
``bid_informative`` turns off and the bid no longer reweights the range [Heuristic threshold]. Added
after the as-specified ablation showed the bid update costing 72 bb/100 vs. fixed bidders.

Fold rates by size [deviation from TDD §13.1's three buckets]: small (<= 0.45P), medium (<= 0.85P),
large (<= 2P) and overbet (> 2P). With one bucket above 0.85P, the fold rate for a pot-size bet was
learned from 14x-pot shoves; GTO Wizard folded 56% to bets of 0.85-2P but 74% to overbets.

Fold rates by revealed bid [extension, TDD Appendix A]: both bids are revealed before postflop
betting, and a bid that depends on the hand says something about whether the bidder will fold.
GTO Wizard bids less with made hands: against it our flop bets were called 52% of the time in its
lowest bid quartile and 4% in its highest. Each fold observation is therefore also counted in a
(size bucket, bid tercile) cell, the tercile being the midrank of this hand's bid / pot among
the opponent's earlier bids / pots. The cell estimate is shrunk to the pooled bucket:
    f = (k f_pooled + a_cell) / (k + a_cell + b_cell),  k = ``fold_bid_prior`` pseudo-observations
[Canonical: empirical-Bayes shrinkage]. The cells are used for a size bucket only when a G-test
rejects "equal fold rates in the three terciles" at 1% (``bid_folds_differ``), so a bidder whose bid
says nothing about its folds keeps the pooled rate. (The range update's R^2 gate is the wrong test
here: GTO Wizard's bid predicts its folds well but fits the b*_o(h) bid model worse than a constant,
R^2 about -1.5, so that gate kept this off on 76% of decisions in the first run.) A constant bidder
lands every hand in the middle tercile, so its cells never differ.

Exploit weight (§13.4)
    lambda = lambda_max * min(1, n_eff / n0) * min(1, max(0, S) / S0) * penalty,
    S = chips won so far this match; ``penalty`` is multiplied by ``change_penalty`` (0.5: halved) on a
    change trigger and recovers with the stats half-life [Heuristic].
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from apbot.opponents.tracker import ActionEvent
from apbot.strategy.params import StrategyParams

# ---------------------------------------------------------------------- Beta statistics


@dataclass
class BetaStat:
    halflife: float
    a: float = 0.0  # decayed event count
    b: float = 0.0  # decayed non-event count

    @property
    def gamma(self) -> float:
        return 2.0 ** (-1.0 / self.halflife)

    def observe(self, event: bool) -> None:
        if event:
            self.a += 1.0
        else:
            self.b += 1.0

    def decay(self) -> None:
        g = self.gamma
        self.a *= g
        self.b *= g

    @property
    def mean(self) -> float:
        return (1.0 + self.a) / (2.0 + self.a + self.b)

    @property
    def raw_rate(self) -> float:
        n = self.a + self.b
        return self.a / n if n > 0 else 0.5

    @property
    def n_eff(self) -> float:
        return self.a + self.b


@dataclass
class TrackedStat:
    """Decision window plus the short/long windows for change detection."""

    main: BetaStat
    short: BetaStat
    long: BetaStat

    @classmethod
    def make(cls, p: StrategyParams) -> TrackedStat:
        return cls(BetaStat(p.halflife), BetaStat(p.short_halflife), BetaStat(p.long_halflife))

    def observe(self, event: bool) -> None:
        for s in (self.main, self.short, self.long):
            s.observe(event)

    def decay(self) -> None:
        for s in (self.main, self.short, self.long):
            s.decay()

    def z(self) -> float:
        p_l = min(max(self.long.raw_rate, 1e-3), 1 - 1e-3)
        n_s = self.short.n_eff
        return (self.short.raw_rate - p_l) / np.sqrt(p_l * (1 - p_l) / max(n_s, 1e-9))

    def reset_to_short(self) -> None:
        self.long.a, self.long.b = self.short.a, self.short.b
        self.main.a, self.main.b = self.short.a, self.short.b


# ---------------------------------------------------------------------- Kaplan-Meier


def kaplan_meier(times: np.ndarray, observed: np.ndarray, weights: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted product-limit estimator.

    Returns (event_times, mass_at_each, tail_mass): the jumps of F = 1 - S at the distinct observed
    event times, and the mass left beyond the last event (nonzero when the largest values are
    censored). Ties between an event and a censoring time count the event first (the usual
    convention: censored observations are at risk at their own time).
    """
    t = np.asarray(times, float)
    d = np.asarray(observed, bool)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, float)
    if len(t) == 0:
        return np.empty(0), np.empty(0), 1.0
    ev_times = np.unique(t[d])
    surv = 1.0
    mass = np.empty(len(ev_times))
    for j, tj in enumerate(ev_times):
        at_risk = w[t >= tj].sum()
        events = w[(t == tj) & d].sum()
        new = surv * (1.0 - events / at_risk) if at_risk > 0 else surv
        mass[j] = surv - new
        surv = new
    return ev_times, mass, max(surv, 0.0)


# ---------------------------------------------------------------------- likelihood helpers


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def action_likelihood(pct: np.ndarray, aggressive: bool, q_aggr: float, tau: float,
                      q_fold: float = 0.0, eps: float = 0.0) -> np.ndarray:
    """P(action | h) under the threshold-range model [Heuristic]: an opponent who is aggressive with
    probability q plays aggressively with the strongest q share of its range, folds the weakest
    ``q_fold`` share, and plays passively (check/call) with the rest. Soft edges of width ``tau``.
    ``pct`` is each combo's strength percentile within the opponent's current range.

    ``eps`` > 0 contaminates the threshold model [Canonical: Huber's (1964) epsilon-contamination,
    F = (1 - eps) G + eps H]: with probability eps the action is chosen independently of the hand,
    aggressive with the same marginal rate q, folding with rate q_fold. Then
        P(aggressive | h) = (1 - eps) T(h) + eps q,
    and both components have marginal aggression q, so the mixture keeps the rate the model measured.
    Without it, a raise with a hand below the threshold has likelihood 1e-4 (the clip), i.e. the model
    rules out raises that aren't value-ordered; against a bot whose raises are 55-60% exploration with
    random hands that biased our equity 0.14-0.20 low (docs/adversarial-evaluation.md §4.4).
    eps = 0 is exactly the original function."""
    p_aggr = _sigmoid((pct - (1.0 - q_aggr)) / tau)
    if aggressive:
        return np.clip((1.0 - eps) * p_aggr + eps * q_aggr, 1e-4, 1.0)
    p_fold = _sigmoid((q_fold - pct) / tau) if q_fold > 0 else 0.0
    passive = (1.0 - eps) * (1.0 - p_aggr - p_fold) + eps * max(0.0, 1.0 - q_aggr - q_fold)
    return np.clip(passive, 1e-4, 1.0)


def below_threshold(pct: float, q_aggr: float, tau: float) -> tuple[bool, float]:
    """Is a combo at percentile ``pct`` clearly below the aggression threshold 1 - q, and what share
    of the range is (the exposure)? Used to estimate eps from showdowns.

    Derivation: under the mixture, P(pct < t | aggressive) = [(1 - eps) int_0^t T + eps q t] / q.
    With t = 1 - q - 3 tau the threshold part is the logistic tail, int_0^t T ~ tau ln(1 + e^-3)
    ~ 0.049 tau (0.0024 at tau = 0.05), negligible next to eps q t, so E[1{pct < t}] ~ eps t and
    eps-hat = sum(1{pct < t}) / sum(t) over observed aggressive actions [method of moments]."""
    t = max(0.0, 1.0 - q_aggr - 3.0 * tau)
    return bool(pct < t), t


def bid_likelihood(x: float, opp_b_star: np.ndarray, beta: float, s: float) -> np.ndarray:
    """L(h) for an exactly observed bid x (TDD §9.7): normal density of log(x+1) around m_h."""
    m_h = np.log(beta * np.maximum(opp_b_star, 0.0) + 1.0)
    z = (np.log(x + 1.0) - m_h) / s
    return np.exp(-0.5 * z * z)


# ---------------------------------------------------------------------- the model


def _wvar(x: np.ndarray, w: np.ndarray) -> float:
    m = float(np.average(x, weights=w))
    return float(np.average((x - m) ** 2, weights=w))


STATS = (
    "pf_open", "pf_limp_fold", "pf_iso", "pf_fold_vs_raise", "pf_reraise",
    "fold_small", "fold_medium", "fold_large", "fold_overbet", "raise_vs_bet", "bet_when_checked", "shove",
)
KEY_STATS = ("pf_open", "pf_fold_vs_raise", "fold_medium", "fold_large", "raise_vs_bet", "bet_when_checked")


def size_bucket(bet: int, pot_before: int) -> str:
    f = bet / max(pot_before, 1)
    if f <= 0.45:
        return "fold_small"
    if f <= 0.85:
        return "fold_medium"
    return "fold_large" if f <= 2.0 else "fold_overbet"


FOLD_BUCKETS = ("fold_small", "fold_medium", "fold_large", "fold_overbet")


def facing_bucket(facing: int, pot_before: int) -> str:
    """Size bucket of the bet an actor is facing, as a fraction of the pot BEFORE that bet.
    ``ActionEvent.pot_before`` already contains the bet being faced, so for an unopened bet the pot
    the bettor saw is pot_before - facing; this is the same quantity ``fold_to_bet(b, pot)`` is
    asked about (b / pot). Bucketing facing / pot_before instead put a 15x-pot shove at 0.94 (and a
    pot bet at 0.5), so observations and queries used different buckets [bug fixed 2026-12-08]. For
    a raise the ratio is relative to the pot after the bet that was raised: an approximation."""
    return size_bucket(facing, max(pot_before - facing, 1))


@dataclass
class BidObs:
    bid: int
    pot: int  # pot entering the auction
    hand: int


@dataclass
class OpponentModel:
    params: StrategyParams = field(default_factory=StrategyParams)
    change_detection: bool = False
    stats: dict[str, TrackedStat] = field(default_factory=dict)
    bids: list[BidObs] = field(default_factory=list)
    calib: list[tuple[float, float]] = field(default_factory=list)  # (b*_o(h), observed bid)
    beta: float = 1.0
    s_bid: float = 0.7
    bid_space: str = "pot"  # which space F was last estimated in ("pot" = X / P, "chips" = X)
    bid_informative: bool = True  # until calibrated, assume the bid follows the §9.7 model
    bid_r2: float = float("nan")
    penalty: float = 1.0
    hand: int = 0
    triggers: list[tuple[int, str, float]] = field(default_factory=list)
    bid_conditioned_folds: bool = False  # use the (size, bid tercile) cells in fold_to_bet
    bid_bin: int | None = None  # this hand's bid tercile, once the auction is revealed
    fold_by_bid: dict[tuple[str, int], BetaStat] = field(default_factory=dict)
    # this hand's auction outcome from the OPPONENT's side ("won" / "lost" / "tie"), once revealed
    card_state: str | None = None
    raise_by_state: dict[str, BetaStat] = field(default_factory=dict)
    # decayed showdown evidence for eps: below-threshold aggressive actions, and their exposure
    eps_hits: float = 0.0
    eps_exposure: float = 0.0

    def __post_init__(self) -> None:
        self.stats = {k: TrackedStat.make(self.params) for k in STATS}
        self.beta, self.s_bid = self.params.beta0, self.params.s_bid0
        self.fold_by_bid = {(k, b): BetaStat(self.params.halflife) for k in FOLD_BUCKETS for b in range(3)}
        self.raise_by_state = {s: BetaStat(self.params.halflife) for s in ("won", "lost", "tie")}

    # ---- action statistics
    def observe_action(self, e: ActionEvent, first_preflop_sb: bool) -> None:
        st = self.stats
        if e.street == 0:
            if first_preflop_sb:  # small blind's first decision: open-raise / limp / fold
                st["pf_open"].observe(e.aggressive)
                st["pf_limp_fold"].observe(e.kind == "fold")
            elif e.facing == 0:  # big blind facing a limp
                st["pf_iso"].observe(e.aggressive)
            elif e.facing > 0:
                st["pf_fold_vs_raise"].observe(e.kind == "fold")
                st["pf_reraise"].observe(e.aggressive)
        else:
            if e.facing > 0:
                bucket = facing_bucket(e.facing, e.pot_before)
                st[bucket].observe(e.kind == "fold")
                if self.bid_bin is not None:
                    self.fold_by_bid[(bucket, self.bid_bin)].observe(e.kind == "fold")
                st["raise_vs_bet"].observe(e.aggressive)
                if self.card_state is not None:
                    self.raise_by_state[self.card_state].observe(e.aggressive)
            else:
                st["bet_when_checked"].observe(e.aggressive)
        if e.kind != "fold":
            st["shove"].observe(e.all_in and e.aggressive)

    def fold_to_bet(self, bet: float, pot: float) -> float:
        bucket = size_bucket(int(round(bet)), int(pot))
        pooled = self.stats[bucket].main.mean
        if not (self.bid_conditioned_folds and self.bid_bin is not None and self.bid_folds_differ(bucket)):
            return pooled
        c, k = self.fold_by_bid[(bucket, self.bid_bin)], self.params.fold_bid_prior
        return (k * pooled + c.a) / (k + c.a + c.b)

    def bid_folds_differ(self, bucket: str) -> bool:
        """G-test (likelihood ratio) of "the fold rate is the same in all three bid terciles" on the
        decayed counts of ``bucket``; True when it is rejected at 1% (G > 9.21, chi^2 with 2 df)
        [Canonical test; decayed counts used as counts, an approximation]."""
        cells = [self.fold_by_bid[(bucket, b)] for b in range(3)]
        a, n = np.array([c.a for c in cells]), np.array([c.a + c.b for c in cells])
        if n.sum() <= 0:
            return False
        p0 = min(max(a.sum() / n.sum(), 1e-9), 1 - 1e-9)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.clip(np.where(n > 0, a / n, p0), 1e-9, 1 - 1e-9)
        g = 2.0 * float(np.sum(a * np.log(p / p0) + (n - a) * np.log((1 - p) / (1 - p0))))
        return g > self.params.fold_bid_g

    def rate(self, name: str) -> float:
        return self.stats[name].main.mean

    def rate_with_prior(self, name: str, prior: float, strength: float = 2.0) -> float:
        """Posterior mean under a Beta(strength*prior, strength*(1-prior)) prior instead of Beta(1,1):
        lets range likelihoods start from the TDD §8 defaults (raise 50% / call 30% / fold 20%)."""
        s = self.stats[name].main
        return (strength * prior + s.a) / (strength + s.a + s.b)

    def n_eff(self, name: str) -> float:
        return self.stats[name].main.n_eff

    def raise_rate(self) -> float:
        """The raise-over-bet rate used for the raiser's range. Pooled ``raise_vs_bet`` unless
        ``raise_by_card_state``: then this hand's auction-outcome cell, shrunk to the pooled rate,
            q = (k q_pooled + a_cell) / (k + a_cell + b_cell)
        [Canonical: empirical-Bayes shrinkage]. Why: the pooled rate mixes situations; counter_cbet
        raised 19-29% of bets after losing the card while the pooled estimate was 14-20%, so the
        raiser's range was taken too narrow (docs/adversarial-evaluation.md §4.4)."""
        pooled = self.stats["raise_vs_bet"].main.mean
        if not self.params.raise_by_card_state or self.card_state is None:
            return pooled
        c, k = self.raise_by_state[self.card_state], self.params.raise_state_prior
        return (k * pooled + c.a) / (k + c.a + c.b)

    def observe_contamination(self, below: bool, exposure: float) -> None:
        """One showdown of a postflop aggressive action: was the hand clearly below the threshold,
        and what share of the range was (``below_threshold``)."""
        self.eps_hits += float(below)
        self.eps_exposure += exposure

    @property
    def contamination(self) -> float:
        """eps-hat = (k eps0 + hits) / (k + exposure), clipped to [0, contamination_max]: the method
        of moments estimate of ``below_threshold``, shrunk to eps0 with k pseudo-units of exposure.
        Bias [Canonical problem: missing not at random]: only hands that reach showdown are seen,
        and a raiser who bluffed may give up before it, so eps is if anything underestimated."""
        p = self.params
        k = p.contamination_prior_n
        eps = (k * p.contamination_eps0 + self.eps_hits) / (k + self.eps_exposure)
        return float(min(max(eps, 0.0), p.contamination_max))

    # ---- auction
    def observe_bid(self, bid: int, pot: int) -> None:
        """Record this hand's revealed bid; first place it in a tercile of the earlier bids."""
        self.bid_bin = self._bid_tercile(bid, max(pot, 1))
        self.bids.append(BidObs(bid, max(pot, 1), self.hand))

    def _bid_tercile(self, bid: int, pot: int) -> int | None:
        """Midrank of bid / pot among the opponent's earlier bids / pots, as 0/1/2. None until
        ``f_confident`` bids have been seen. Always bid / pot, not F's bid space: a hand-dependent
        bidder scales with the pot (GTO Wizard bids ~1.2x pot), and in chips the tercile tracked pot
        size instead (F's space was "chips" on 42% of decisions vs GTO Wizard). For a fixed-chip
        bidder bid / pot tracks pot size only, and the G-test keeps the pooled rate unless folds
        really depend on it."""
        hist = self.bids[-self.params.fold_bid_window :]
        if len(hist) < self.params.f_confident:
            return None
        x, xs = bid / pot, np.array([b.bid / b.pot for b in hist], float)
        pct = (np.sum(xs < x) + 0.5 * np.sum(xs == x)) / len(xs)
        return 0 if pct < 1 / 3 else 1 if pct < 2 / 3 else 2

    def bid_distribution(self, pot: int, max_value: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Atoms (opponent bids in chips at this pot, probabilities) from KM in the bid space that
        fits better (module docstring), or None if fewer than ``f_confident`` observations. Mass
        beyond the last event goes above ``max_value``."""
        if len(self.bids) < self.params.f_confident:
            return None
        bid = np.array([b.bid for b in self.bids], float)
        pots = np.array([b.pot for b in self.bids], float)
        age = self.hand - np.array([b.hand for b in self.bids])
        w = 2.0 ** (-age / self.params.halflife)
        v_chips, v_pot = _wvar(np.log1p(bid), w), _wvar(np.log1p(bid) - np.log(pots), w)
        self.bid_space = "chips" if v_chips < v_pot - 1e-9 else "pot"  # ties (e.g. one pot size) -> pot
        x = bid if self.bid_space == "chips" else bid / pots
        times, mass, tail = kaplan_meier(x, np.ones(len(x), bool), w)
        values = np.round(times if self.bid_space == "chips" else times * pot)
        if tail > 1e-12:
            values, mass = np.r_[values, max_value + 1], np.r_[mass, tail]
        return values, mass / mass.sum()

    def add_calibration(self, opp_b_star: float, bid: int) -> None:
        self.calib.append((opp_b_star, float(bid)))
        if len(self.calib) >= self.params.calib_min_obs:
            self._fit_calibration()

    def _fit_calibration(self) -> None:
        b_star, x = np.array(self.calib).T
        lx = np.log(x + 1.0)
        best = None
        for beta in np.geomspace(0.05, 20.0, 61):
            r = lx - np.log(beta * b_star + 1.0)
            mse = float(np.mean(r * r))
            if best is None or mse < best[0]:
                best = (mse, beta)
        assert best is not None
        self.beta, self.s_bid = float(best[1]), float(max(np.sqrt(best[0]), 0.2))
        var = float(np.var(lx))
        self.bid_r2 = 1.0 - best[0] / var if var > 1e-9 else 0.0
        self.bid_informative = self.bid_r2 >= self.params.calib_r2_min

    # ---- per-hand bookkeeping
    def end_hand(self) -> None:
        self.hand += 1
        self.bid_bin = None
        self.card_state = None
        for s in self.stats.values():
            s.decay()
        for c in self.fold_by_bid.values():
            c.decay()
        for c in self.raise_by_state.values():
            c.decay()
        g = 2.0 ** (-1.0 / self.params.halflife)  # same forgetting as the action statistics
        self.eps_hits *= g
        self.eps_exposure *= g
        self.penalty = min(1.0, self.penalty * 2.0 ** (1.0 / self.params.halflife))
        if self.change_detection:
            self._detect_changes()

    def _detect_changes(self) -> None:
        for name in KEY_STATS:
            s = self.stats[name]
            if s.short.n_eff < self.params.z_min_obs or s.long.n_eff < 2 * self.params.z_min_obs:
                continue
            z = s.z()
            if abs(z) > self.params.z_trigger:
                self.penalty *= self.params.change_penalty
                s.reset_to_short()
                self.triggers.append((self.hand, name, float(z)))

    def exploit_lambda(self, n_eff: float, bankroll: float) -> float:
        p = self.params
        confidence = min(1.0, n_eff / p.n0)
        cushion = min(1.0, max(0.0, bankroll) / p.s0)
        return float(p.lambda_max * confidence * cushion * self.penalty)


@dataclass
class AntiPush:
    """When to cap our bid at b* (TDD §9.4). Three modes:

    ``rho`` (TDD §9.4, the frozen final): rho = share of the last ``window`` WON auctions whose price
    exceeded b*; cap when rho > rho0. Two defects measured in docs/adversarial-evaluation.md §4.3/§5:
      * The window advances only when we win. Against a regime we never win (bid_everything inside
        switch_bid) rho is frozen at the last regime's value, so the cap kept binding on 20-33% of
        auctions and lowered the price the overbidder paid: +823 bb/100 for cap off vs. switch_bid.
      * Pricing above b* is not evidence of pushing. Our bid is the best response b_opt to the
        opponent's bid distribution F, which already trades the occasional win above b* against
        making a high bidder pay more; against an opponent whose bid is independent of ours, b_opt is
        EV-optimal under F and the cap can only lower EV. It fired on 61% of auctions vs. the sniper.

    ``calibrated``: pushing means the opponent's bid depends on OUR bid beyond what F captures (it
    aims just under it). Test that directly. For each auction where F is available, F forecasts
    pi = P_F(b* < X < bid); record y = 1{b* < x < bid}. Over the last ``window`` auctions (all of
    them, so the window never freezes), under "F is calibrated and X is independent of our bid",
    E[sum y] = sum pi and Var = sum pi (1 - pi) (independent Bernoulli trials, normal approximation)
    [Canonical: calibration of probability forecasts, Dawid 1982]. Cap when
        z = (sum y - sum pi) / sqrt(sum pi (1 - pi)) > z_push  and  sum y >= min_events.
    ``min_events`` guards the normal approximation when F says such prices are nearly impossible.

    ``off``: never cap.
    """

    window: int = 50
    min_obs: int = 10
    rho0: float = 0.3
    mode: str = "rho"
    z_push: float = 2.33
    min_events: int = 5
    history: deque = field(default_factory=deque)  # rho mode: price > b* for each won auction
    forecasts: deque = field(default_factory=deque)  # calibrated mode: (y, pi) for each auction

    def __post_init__(self) -> None:
        if self.mode not in ("rho", "calibrated", "off"):
            raise ValueError(f"unknown anti-push mode {self.mode!r}")

    def record_win(self, price: float, b_star: float) -> None:
        self.history.append(price > b_star)
        while len(self.history) > self.window:
            self.history.popleft()

    def record_forecast(self, opp_bid: float, b_star: float, bid: float, pi: float) -> None:
        """One auction where F forecast pi = P_F(b* < X < bid) before the bids were revealed."""
        self.forecasts.append((b_star < opp_bid < bid, float(pi)))
        while len(self.forecasts) > self.window:
            self.forecasts.popleft()

    @property
    def rho(self) -> float:
        return float(np.mean(self.history)) if self.history else 0.0

    @property
    def excess_z(self) -> float:
        """Standardized excess of observed (b*, bid) prices over F's forecast; 0 without data."""
        if not self.forecasts:
            return 0.0
        y, pi = np.array(self.forecasts, float).T
        var = float(np.sum(pi * (1.0 - pi)))
        excess = float(np.sum(y) - np.sum(pi))
        if var <= 1e-12:
            return float("inf") if excess > 0 else 0.0
        return excess / np.sqrt(var)

    @property
    def triggered(self) -> bool:
        if self.mode == "off":
            return False
        if self.mode == "rho":
            return len(self.history) >= self.min_obs and self.rho > self.rho0
        if len(self.forecasts) < self.min_obs:
            return False
        events = sum(1 for y, _ in self.forecasts if y)
        return events >= self.min_events and self.excess_z > self.z_push
