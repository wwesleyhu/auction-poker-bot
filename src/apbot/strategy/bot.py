"""The strategy bot (strategy TDD §3 pipeline), with every component behind an ablation switch.

Per decision:
    sync (card removal, auction outcome, reconstructed opponent actions -> range + model updates)
    -> clock budget -> lead lock -> {bid | preflop | postflop} -> legality check -> action.
Per hand end: final opponent actions, showdown calibration, decay of the statistics, change
detection, lambda history, hand log record.

The bot keeps two models: ``model`` (the opponent) and ``self_model`` (our own actions, modeled the
same way). ``self_range`` is our range as the opponent could infer it, which the MDF defense and the
river bluff share need (§12.2).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from apbot.core.combos import COMBOS, combo_index, hand_class
from apbot.core.config import GameConfig
from apbot.core.interfaces import BaseBot
from apbot.core.types import Action, Bid, Call, Check, Fold, HandResult, MatchInfo, Raise, RoundView
from apbot.eval.equity import board_ranks
from apbot.eval.hand_eval import warm_up
from apbot.eval.preflop_tables import load as load_tables
from apbot.logs.hand_log import HandLog
from apbot.opponents.model import (
    AntiPush,
    OpponentModel,
    action_likelihood,
    below_threshold,
    bid_likelihood,
    facing_bucket,
)
from apbot.opponents.range import Range
from apbot.opponents.tracker import ActionEvent, HandTracker, event_for
from apbot.strategy import betting, bidding
from apbot.strategy.clock import Clock, measure_rollout_rate
from apbot.strategy.match import is_locked, locked_action
from apbot.strategy.params import Ablation, StrategyParams
from apbot.strategy.preflop import PreflopPolicy
from apbot.strategy.value_of_info import auction_equities, b_star, opp_b_star, with_implied_odds


@dataclass
class _Hand:
    """Per-hand state, reset in new_hand."""

    opp_range: Range
    self_range: Range
    street_start: Range
    street: int = 0
    raised: int = 0
    locked: bool = False
    auction: dict | None = None  # filled when we bid
    auction_seen: bool = False
    opp_acted_preflop: bool = False
    me_acted_preflop: bool = False
    t_used: float = 0.0
    events: list = field(default_factory=list)
    decisions: list = field(default_factory=list)  # postflop sizing traces (betting.Decision.detail)
    last_decision: object = None  # the latest betting.Decision (replay/diagnostics)
    # opponent postflop aggressive actions awaiting a showdown: (percentile of every combo, q used)
    aggr_pending: list = field(default_factory=list)


class AuctionBot(BaseBot):
    def __init__(self, flags: Ablation | None = None, params: StrategyParams | None = None,
                 name: str = "apbot", log_path: str | None = None) -> None:
        self.flags = flags if flags is not None else Ablation()
        self.p = params if params is not None else StrategyParams()
        self.name, self.log_path = name, log_path

    # ------------------------------------------------------------------ match / hand lifecycle
    def new_match(self, cfg: GameConfig, rng: np.random.Generator) -> None:
        super().new_match(cfg, rng)
        warm_up()
        self.tables = load_tables()
        self.preflop = PreflopPolicy(self.tables, self.p, self.p.kappa_a if self.flags.aux_bonus else 0.0,
                                     cfg.big_blind)
        rate = measure_rollout_rate(rng) if self.flags.time_manager else 0.0
        self.clock = Clock(self.p, cfg, self.flags.time_manager, rate)
        self.model = OpponentModel(self.p, change_detection=self.flags.change_detection,
                                   bid_conditioned_folds=self.flags.auction_conditioning)
        self.self_model = OpponentModel(self.p)
        self.anti_push = AntiPush(self.p.anti_push_window, self.p.anti_push_min_obs, self.p.rho0,
                                  self.p.anti_push_mode, self.p.anti_push_z, self.p.anti_push_min_events)
        self.lambda_history: list[float] = []
        self.auction_log: list[dict] = []
        self.hand_times: list[float] = []
        self.repairs = 0
        self.log = HandLog(self.log_path) if self.log_path else None

    def new_hand(self, info: MatchInfo, view: RoundView) -> None:
        opp_range = Range.uniform(view.hole, floor=self.p.eps_range)
        self.h = _Hand(opp_range=opp_range, self_range=Range.uniform((), floor=self.p.eps_range),
                       street_start=opp_range.copy())
        hands_left = self.cfg.n_rounds - info.round_num + 1
        self.h.locked = self.flags.lead_lock and is_locked(info.bankroll, hands_left, self.p.lock_margin,
                                                           self.cfg.big_blind, self.cfg.small_blind)
        self.tracker = HandTracker()
        self.tracker.new_hand(view)
        self.seat = view.seat
        self.info = info

    def act(self, info: MatchInfo, view: RoundView) -> Action:
        t0 = time.perf_counter()
        self.info = info
        self._sync(view)
        if self.h.locked:
            action = locked_action(view)
        elif view.auction:
            action = self._bid(info, view)
        elif view.street == 0:
            action = self.preflop.decide(view, self.h.opp_range, self.model, self.h.raised)
        else:
            action = self._postflop(info, view)
        action = self._legal(view, action)
        mine = event_for(view, action)
        if mine is not None:
            self._on_event(mine, view.board, is_opp=False)
        if isinstance(action, Raise):
            self.h.raised += 1
        self.tracker.record(view, action)
        self.h.t_used += time.perf_counter() - t0
        return action

    def hand_over(self, info: MatchInfo, result: HandResult) -> None:
        t0 = time.perf_counter()
        board = result.board
        for e in self.tracker.finish(result, self.cfg.starting_stack):
            self._on_event(e, board, is_opp=True)
        self._resolve_auction(result.bids, board)
        if result.opp_hole and self.h.aggr_pending:
            # where the shown hand sat in the range at each of its postflop aggressive actions; the
            # range is over pre-auction 2-card combos, so use opp_hole[:2] (engine appends the auction card)
            idx = combo_index(*sorted(result.opp_hole[:2]))
            for pct, q in self.h.aggr_pending:
                below, exposure = below_threshold(float(pct[idx]), q, self.p.likelihood_tau)
                self.model.observe_contamination(below, exposure)
        a = self.h.auction
        if a is not None and result.opp_hole and None not in result.bids and self.flags.auction_conditioning:
            # the engine appends the auction card last, so [:2] are the pre-auction hole cards
            pre_auction = np.array([sorted(result.opp_hole[:2])], np.int8)
            bs = opp_b_star(pre_auction, board[:3], a["pot"], self.p.m_calibration, self.rng)[0]
            self.model.add_calibration(float(bs), int(result.bids[1 - result.seat]))
        if a is not None and None not in result.bids:
            a["opp_bid"] = int(result.bids[1 - result.seat])
            a["opp_hole2"] = sorted(result.opp_hole[:2]) if result.opp_hole else None
            self.auction_log.append(a)
        self.model.end_hand()
        self.self_model.end_hand()
        lam = self.model.exploit_lambda(self.p.n0, info.bankroll) if self.flags.exploits else 0.0
        self.lambda_history.append(lam)
        self.h.t_used += time.perf_counter() - t0
        self.hand_times.append(self.h.t_used)
        self.clock.observe_hand(self.h.t_used, info)
        if self.log is not None:
            self.log.write(dict(
                hand_id=info.round_num, seat=result.seat, hole=list(result.my_hole), board=list(board),
                actions=self.h.events, decisions=self.h.decisions, auction=a,
                showdown={"opp_hole": list(result.opp_hole) or None},
                chips=result.my_delta, bankroll=info.bankroll, **{"lambda": lam},
                budget_ms=1e3 * self.h.t_used,
            ))

    # ------------------------------------------------------------------ observations
    def _sync(self, view: RoundView) -> None:
        h = self.h
        h.opp_range.remove_blocked(view.hole)  # our third card, once we have it
        events = self.tracker.observe(view)
        for e in events:
            if e.street < view.street:  # the previous street's closing action
                self._on_event(e, view.board, is_opp=True)
        if view.street > 0:
            self._resolve_auction(view.bids, view.board)
        if view.street != h.street:
            h.opp_range.remove_blocked(view.board)
            h.self_range.remove_blocked(view.board)
            h.street = view.street
            h.street_start = h.opp_range.copy()
        for e in events:
            if e.street >= view.street:
                self._on_event(e, view.board, is_opp=True)

    def _resolve_auction(self, bids, board) -> None:
        h, a = self.h, self.h.auction
        if h.auction_seen or a is None or bids is None or None in bids:
            return
        h.auction_seen = True
        x, mine = int(bids[1 - self.seat]), int(bids[self.seat])
        self.model.observe_bid(x, a["pot"])
        self.model.card_state = "won" if x > mine else "lost" if x < mine else "tie"  # opponent's side
        if mine > x:
            self.anti_push.record_win(x, a["b_star"])
        if a.get("push_pi") is not None:
            self.anti_push.record_forecast(x, a["b_star"], mine, a["push_pi"])
        if self.flags.auction_conditioning and not self.h.locked and self.model.bid_informative:
            live = h.opp_range.w > 0
            m = self.clock.opp_delta_rollouts(self.info)
            bs = np.zeros(len(COMBOS))
            bs[live] = opp_b_star(COMBOS[live], board[:3], a["pot"], m, self.rng)
            h.opp_range.update(bid_likelihood(x, bs, self.model.beta, self.model.s_bid))

    def _on_event(self, e: ActionEvent, board, is_opp: bool) -> None:
        """Bayes-update the actor's range with the threshold-range likelihood, then its statistics."""
        h, p = self.h, self.p
        model = self.model if is_opp else self.self_model
        rng_ = h.opp_range if is_opp else h.self_range
        actor_seat = (1 - self.seat) if is_opp else self.seat
        acted = h.opp_acted_preflop if is_opp else h.me_acted_preflop
        first_sb = e.street == 0 and actor_seat == 0 and not acted
        if e.street == 0:
            if is_opp:
                h.opp_acted_preflop = True
            else:
                h.me_acted_preflop = True
        h.events.append(dict(street=e.street, who="opp" if is_opp else "me", type=e.kind,
                             amt=e.to if e.aggressive else e.facing, pot=e.pot_before))
        if e.kind != "fold" and not h.locked:
            if e.street == 0:
                strength = self.preflop.opponent_strength()
                prior = p.prior_raise_frac
                fold_prior = 1.0 - p.prior_raise_frac - p.prior_call_frac  # TDD §8 default: 20%
                if first_sb:
                    q_a = model.rate_with_prior("pf_open", prior)
                    q_f = model.rate_with_prior("pf_limp_fold", fold_prior)
                elif e.facing == 0:
                    q_a, q_f = model.rate_with_prior("pf_iso", prior), 0.0
                else:
                    q_a = model.rate_with_prior("pf_reraise", prior)
                    q_f = model.rate_with_prior("pf_fold_vs_raise", fold_prior)
            else:
                strength = board_ranks(COMBOS, board[: e.street]).astype(float)
                if e.facing == 0:
                    q_a, q_f = model.rate("bet_when_checked"), 0.0
                else:
                    q_a, q_f = model.raise_rate(), model.rate(facing_bucket(e.facing, e.pot_before))
            if e.aggressive and e.all_in:
                q_a = model.rate_with_prior("shove", p.prior_raise_frac)
            pct = rng_.percentile(strength)
            q_f = 0.0 if e.aggressive else q_f
            postflop_opp = is_opp and e.street > 0
            eps = model.contamination if (postflop_opp and p.raise_contamination) else 0.0
            rng_.update(action_likelihood(pct, e.aggressive, q_a, p.likelihood_tau, q_f, eps))
            if postflop_opp and e.aggressive and p.raise_contamination:
                h.aggr_pending.append((pct, q_a))  # scored at showdown (hand_over)
        model.observe_action(e, first_sb)

    # ------------------------------------------------------------------ decisions
    def _bid(self, info: MatchInfo, view: RoundView) -> Action:
        p, h = self.p, self.h
        pot, (_, max_bid) = view.pot, view.bid_bounds or (0, 0)
        if self.clock.fallback(info):
            d = float(self.tables.aux_bonus[hand_class(*view.hole)])
            bstar = p.mu * pot * d / (1 - d)
            h.auction = dict(pot=pot, b_star=bstar, delta=d, bid=bidding.clip_legal(bstar, view.bid_bounds),
                             b_opt=None, capped=False)
            return Bid(h.auction["bid"])
        n = self.clock.budget(info, "auction", pot)
        eq = auction_equities(view.hole, view.board, h.opp_range, n, self.rng)
        bstar = b_star(eq, pot, p.mu)
        b, b_opt, capped, dist = bstar, None, False, None
        value = with_implied_odds(eq, p.mu)  # the card valued consistently with b* (value_of_info)
        if self.flags.bid_opt:
            dist = self.model.bid_distribution(pot, max_bid)
            if dist is not None:
                b_opt = bidding.bid_opt(value, pot, dist[0], max_bid, dist[1])
                b = b_opt
        if self.flags.anti_push_noise:
            if self.anti_push.triggered and b > bstar:
                b, capped = bstar, True
            if p.bid_binning:
                b = bidding.bin_bid(b, pot)
            if dist is not None:
                b = bidding.ev_aware_noise(b, p.eta, self.rng, value, pot, dist[0], max_bid, dist[1],
                                           p.noise_ev_tol)
            else:
                b = bidding.add_noise(b, p.eta, self.rng)
        bid = bidding.clip_legal(b, view.bid_bounds)
        # F's forecast that the opponent's bid lands in (b*, our bid): the calibrated anti-push test
        # scores it once the bids are revealed. No randomness: the frozen final's play is unchanged.
        push_pi = (float(np.sum(dist[1][(dist[0] > bstar) & (dist[0] < bid)])) if dist is not None else None)
        h.auction = dict(pot=pot, b_star=bstar, delta=eq.delta, eq_win=eq.eq_win, eq_lose=eq.eq_lose,
                         b_opt=b_opt, bid=bid, capped=capped, hole_class=hand_class(*view.hole), n=n,
                         hole=list(view.hole), flop=list(view.board), hand=info.round_num,
                         push_pi=push_pi, push_rho=self.anti_push.rho, push_z=self.anti_push.excess_z)
        return Bid(bid)

    def _postflop(self, info: MatchInfo, view: RoundView) -> Action:
        h = self.h
        n = self.p.n_min if self.clock.fallback(info) else self.clock.budget(info, "postflop", view.pot)
        lam = self.model.exploit_lambda(self.p.n0, info.bankroll) if self.flags.exploits else 0.0
        ctx = betting.PostflopContext(
            params=self.p, opp_range=h.opp_range, opp_range_street_start=h.street_start,
            self_range=h.self_range,
            model=self.model, self_model=self.self_model, rng=self.rng, n_rollouts=n, lam=lam,
            range_advantage=self.flags.range_advantage, exploits=self.flags.exploits,
        )
        d = betting.decide(view, ctx)
        h.last_decision = d
        if self.log is not None:
            h.decisions.append(dict(street=view.street, pot=view.pot, reason=d.reason, e=d.equity,
                                    bid_bin=self.model.bid_bin, **(d.detail or {})))
        return d.action

    def _legal(self, view: RoundView, action: Action) -> Action:
        """Last line of defense: repair (and count) anything the engine would treat as illegal."""
        legal = view.legal
        if isinstance(action, Bid) and Bid in legal:
            return Bid(bidding.clip_legal(action.amount, view.bid_bounds))
        if isinstance(action, Raise) and Raise in legal:
            lo, hi = view.raise_bounds  # type: ignore[misc]
            return Raise(int(min(max(action.amount, lo), hi)))
        if type(action) in legal and not isinstance(action, (Bid, Raise)):
            return action
        self.repairs += 1
        if Bid in legal:
            return Bid(0)
        if isinstance(action, Raise):
            return Call() if Call in legal else Check()
        return Check() if Check in legal else Fold()
