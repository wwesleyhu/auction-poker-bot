"""Every strategy parameter in one place (strategy TDD §15), plus the ablation switches (TDD §16).

The TDD names a ``config.yaml``; a frozen dataclass is used instead so there is a single typed
source of truth with no YAML dependency. ``dataclasses.replace`` builds variants for tuning.

Tags follow the TDD: values marked [Heuristic] are design choices to be validated by ablation, not
derived results.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ablation:
    """Components switched on, in ladder order A1..A8. A0 = all False."""

    aux_bonus: bool = False  # A1: auction bonus in preflop hand values (TDD §8)
    auction_conditioning: bool = False  # A2: Bayesian range update on the opponent's bid (§9.7)
    range_advantage: bool = False  # A3: betting adjusted for who won the card (§12.3)
    bid_opt: bool = False  # A4: best-response bid against the bid distribution F (§9.3)
    anti_push_noise: bool = False  # A5: anti-push cap + bid noise (§9.4-9.5)
    exploits: bool = False  # A6: opponent-type exploits blended with lambda (§12.4, §13.4)
    change_detection: bool = False  # A7: two-window z-test on key statistics (§13.5)
    time_manager: bool = False  # A8: adaptive rollout budgets + fallback (§7)
    lead_lock: bool = False  # A8: check/fold once the lead is safe (§11); see RULES.md on scoring


LADDER_FLAGS = [
    "aux_bonus", "auction_conditioning", "range_advantage", "bid_opt", "anti_push_noise",
    "exploits", "change_detection", "time_manager",
]


def ladder(step: int, lead_lock: bool | None = None) -> Ablation:
    """Ablation row A<step>: components 1..step on. A8 includes the lead lock unless overridden."""
    on = {f: i < step for i, f in enumerate(LADDER_FLAGS)}
    on["lead_lock"] = (step >= 8) if lead_lock is None else lead_lock
    return Ablation(**on)


@dataclass(frozen=True)
class StrategyParams:
    # ---- TDD §15 table
    kappa_a: float = 0.5  # auction bonus weight in v(c) [Heuristic, tuned]
    mu: float = 1.0  # implied-odds multiplier on b* [Heuristic, tuned]
    eta: float = 0.2  # bid noise half-width [Heuristic]
    rho0: float = 0.3  # anti-push trigger share [Heuristic]
    eps_range: float = 0.02  # range floor [Heuristic]
    halflife: float = 150.0  # stats half-life in hands [Heuristic]
    n0: float = 100.0  # exploit confidence threshold [Heuristic]
    lambda_max: float = 0.8
    s0: float = 200.0  # profit cushion in chips
    delta_ra: float = 0.25  # range-advantage shift
    lock_margin: int = 10

    # ---- auction (§9)
    bid_binning: bool = False  # optional §9.5 step 2
    noise_ev_tol: float = 0.10  # EV-aware noise: max EV given up vs. the best bid, x pot [Heuristic]
    anti_push_window: int = 50
    anti_push_min_obs: int = 10  # don't trigger on fewer won auctions [Heuristic guard]
    # Anti-push trigger (docs/adversarial-evaluation.md §4.3, §5): "rho" = TDD §9.4 (share of recent WON
    # auctions priced above b*; default, the frozen final); "calibrated" = cap only when the opponent's
    # bid lands in (b*, our bid) significantly more often than F forecast (calibration test, Dawid
    # 1982), over the last ``anti_push_window`` auctions; "off" = never cap.
    anti_push_mode: str = "rho"
    anti_push_z: float = 2.33  # one-sided 1% normal quantile for the calibration excess [Canonical]
    anti_push_min_events: int = 5  # (b*, bid) prices seen before the test may fire [Heuristic guard]
    f_confident: int = 30  # exact bid observations before F is trusted (§13.2)
    beta0: float = 1.0  # opponent bid likelihood defaults (§9.7)
    s_bid0: float = 0.7
    calib_min_obs: int = 20  # showdowns needed to fit (beta, s) (§13.3)
    calib_r2_min: float = 0.10  # below this, the opponent's bid is treated as uninformative [Heuristic]
    fold_bid_prior: float = 10.0  # shrinkage of bid-tercile fold rates to the pooled rate [Heuristic]
    fold_bid_window: int = 300  # earlier bids used to place this hand's bid in a tercile
    fold_bid_g: float = 9.21  # G-test threshold (chi^2, 2 df, 1%) for using bid-tercile fold rates

    # ---- preflop (§8) [Heuristic]; fractions of all 1326 combos, ranked by v
    open_frac: float = 0.70  # SB raise-first-in range
    iso_frac: float = 0.40  # BB raise vs. a limp
    threebet_frac: float = 0.12
    fourbet_frac: float = 0.04  # facing a re-raise: shove range
    open_size_bb: float = 3.0  # raise-to, in big blinds
    iso_size_mult: float = 4.0  # raise-to = mult * big blind over a limp
    threebet_mult: float = 3.0  # re-raise-to = mult * their raise-to
    prior_raise_frac: float = 0.5  # default opponent ranges before data (§8)
    prior_call_frac: float = 0.3
    likelihood_tau: float = 0.05  # softness of "top q of range" likelihoods, in percentile units

    # ---- postflop (§12)
    bet_menu: tuple[float, ...] = (0.33, 0.66, 1.0)  # pot fractions; all-in is always a candidate
    mdf_slack: float = 0.10  # defend MDF only when equity is within this of pot odds [Heuristic]
    raise_eq: float = 0.60  # value-raise threshold vs. the betting range [Heuristic]
    lost_card_raise_eq: float = 0.60  # §12.3: raise only above this after losing the card
    min_samples_continuing: int = 30
    exploit_fold_margin: float = 0.10  # §12.4 table
    station_fold: float = 0.20
    shover_rate: float = 0.15
    passive_raise_rate: float = 0.05
    passive_value_eq: float = 0.50
    passive_fold_eq: float = 0.75

    # ---- opponent model (§13)
    short_halflife: float = 30.0
    long_halflife: float = 300.0
    z_trigger: float = 3.0
    change_penalty: float = 0.5  # lambda multiplier on a change trigger (§13.5 halves it) [Heuristic]
    z_min_obs: float = 10.0  # short-window effective count needed before testing [Heuristic guard]

    # ---- raise-range model (docs/adversarial-evaluation.md §4.4, §5); both off = the frozen final
    # The raiser's aggression rate q, taken per auction outcome (the raiser won / lost / tied the card)
    # and shrunk to the pooled raise_vs_bet rate with this many pseudo-observations [Canonical:
    # empirical-Bayes shrinkage, as fold_bid_prior].
    raise_by_card_state: bool = False
    raise_state_prior: float = 10.0
    # epsilon-contamination of the postflop threshold likelihood (Huber 1964): with probability eps an
    # aggressive action is independent of hand strength. eps is estimated from showdowns of the
    # opponent's postflop aggressive actions, starting from eps0 with ``contamination_prior_n``
    # pseudo-units of exposure. eps0 small: the model stays close to the threshold model until
    # showdowns say otherwise [Heuristic prior].
    raise_contamination: bool = False
    contamination_eps0: float = 0.05
    contamination_prior_n: float = 10.0
    contamination_max: float = 0.9

    # ---- rollout budgets: fixed (A0-A7) and clock-driven (A8, §7)
    n_auction: int = 3000
    n_postflop: int = 1500
    m_opp_delta: int = 12  # rollouts per opponent combo for b*_o(h) (§9.7)
    m_calibration: int = 400
    kappa_clock: float = 0.03
    n_min: int = 200
    n_max: int = 8000
    fallback_s_per_hand: float = 0.004  # below this time/hand left, table-only play (§7)
    w_auction: float = 3.0
    w_big_pot: float = 2.0
    w_small_pot: float = 1.0
    big_pot: int = 50
