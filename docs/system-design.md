# System Design: Auction Hold'em Pokerbot

**Project:** `auction-pokerbot` (Project 2), package `apbot`
**Game:** MIT Pokerbots 2024 Auction Hold'em. Every rule is in [`RULES.md`](../RULES.md), with line references to the
public engine.
**Scope:** the architecture, the interfaces between components, the math each component must
implement, and how results are measured.
**Status:** Draft v2 (switched from YUTC Auction Poker, whose rules aren't public). The scaffolding is
in place; the components in §11 are still to be written.

**Source tags** (same convention as Project 1):
- **[Canon]**: a standard result, with its source named
- **[Adapted]**: a canon result changed to fit this game
- **[Derived]**: follows from canon pieces, worked out for this project
- **[Design]**: a choice we made
- **[Heuristic]**: a reasonable rule that isn't derived

---

## 1. Goal and success criteria

Build a bot for heads-up no-limit hold'em with a post-flop sealed-bid auction for a third hole card. It must run within
the official 30-seconds-per-1000-hands clock. It is evaluated locally with duplicate deals, and against GTO Wizard's
open-source 2024 bot through the official engine.

The project succeeds if:
1. **Correctness.** The in-process rules port matches the official engine on thousands of random hands
   (`test_conformance.py`). The hand evaluator matches brute force and eval7.
2. **Speed.** Equity runs at ≥ 100k rollouts/s, and a full 1000-hand match through the official engine never runs out of clock.
3. **Ablation.** Each component (threshold bidding → opponent-model bidding) improves duplicate bb/100 against a
   fixed field, with 95% CIs that separate.
4. **Benchmark.** A bb/100 ± CI result against the GTO Wizard bot over enough official matches to be meaningful (§9).

## 2. Non-goals

- Solving the game (CFR or depth-limited subgame solving). GTO Wizard's bot does that; ours is a model-based,
  exploitative baseline that we measure against it.
- Re-implementing the official socket engine. We port only the pure game rules, and use the official engine for final runs.

---

## 3. Architecture

```
                 ┌──────────────────────────────────────────────────────────────┐
                 │ experiments/  bench_equity · build_preflop_table · ablation  │
                 │               run_tournament · run_official_match            │
                 └───────────────┬──────────────────────────────┬───────────────┘
                                 │ names                        │ bot directories
                 ┌───────────────▼─────────────┐   ┌────────────▼──────────────────────┐
                 │ tournament · stats ·        │   │ OFFICIAL engine (external/, eval7) │
                 │ registry                    │   │   ↕ sockets                        │
                 └───────────────┬─────────────┘   │ bots/mit_player.py → mit_adapter   │
                                 │ play_match       └────────────┬──────────────────────┘
     ┌───────────────────────────▼─────────────────────┐        │ skeleton RoundState
     │ engine/match.py        local runner, clock, swaps │        │
     │ engine/holdem_auction  rules port (both hands)   │        │
     └──────────────────────────┬──────────────────────┘        │
                     RoundView   │ (own cards only)    RoundView  │
     ┌──────────────────────────▼────────────────────────────────▼──┐
     │ strategy/  bot (composable), auction, betting                  │◄──► opponents/ baselines, model
     └──────────────────────────┬───────────────────────────────────┘
                                │ int8 card arrays
     ┌──────────────────────────▼──────────┐
     │ eval/  hand_eval (numba), equity    │
     └──────────────────────────┬──────────┘
     ┌──────────────────────────▼──────────┐
     │ core/  cards, config, types (actions, RoundView), Bot protocol, rng │
     └─────────────────────────────────────┘
```

**One bot, two engines** [Design]. A `Bot` gets `RoundView` objects whether it runs in the local runner or through the
official engine via `mit_adapter`. The local runner is for volume: no sockets, so 100k+ hands is feasible. The official
engine is for the final, recruiter-checkable numbers. If the port drifts from the official rules, the conformance test fails.

**Layering rules** [Design], enforced by `tests/test_architecture.py`:

| Layer | May import | Must not import |
|---|---|---|
| `core` | stdlib, numpy | everything else in `apbot` |
| `eval` | `core` | strategy, opponents, engine, tournament |
| `strategy`, `opponents` | `core`, `eval`, each other | engine, tournament |
| `engine` | all lower layers | tournament |

Strategy code can't import the engine, so the only way it learns anything is through `RoundView`. The view holds own hole
cards, never the opponent's. Same spirit as Project 1's "the bot never sees a counterparty's type".

---

## 4. Data model (`core/`)

| Type | Holds | Notes |
|---|---|---|
| card `int` | `rank*4 + suit`, 0..51 | `parse_card("As")` at the adapter boundary |
| `GameConfig` | stacks, blinds, rounds, clock | defaults = official `config.py` |
| `Fold/Call/Check/Raise(amount)/Bid(amount)` | actions | Raise is *raise-to*, as in the official engine |
| `RoundView` | seat, street, auction flag, own hole, board, pips, stacks, bids (after auction), `opp_n_hole`, legal actions, bounds | `pot` and `continue_cost` are derived properties |
| `MatchInfo` | round number, bankroll, clock left | = skeleton `GameState` |
| `HandResult` | deltas, bids, end street, own hole, opp hole **only if showdown** | = skeleton `TerminalState` |
| `Bot` protocol | `new_match`, `new_hand`, `act`, `hand_over` | mirrors the skeleton's three callbacks one to one |

---

## 5. Engines

### 5.1 Rules port (`engine/holdem_auction.py`, implemented)
An immutable `State` mirrors the official `RoundState`. Pure functions: `legal_actions`, `raise_bounds`, `bid_bounds`,
`apply` and `showdown`, each a line-for-line port of the official method. `showdown` scores hands with your
`hand_eval.evaluate`, so hands that reach showdown need the evaluator (milestone 1). The deck positions match the official engine (RULES.md §5), so both engines can replay the same deck.

**Spec tests** (`test_engine_rules.py`): blinds; SB fold = −1; limp/check reaches the auction with the BB to bid;
the winner pays the loser's bid; on a tie both pay and both get cards from `deck[51]`/`deck[50]`;
an all-in tie leaves only Check; showdown; `RoundView` hides the opponent's cards; fallbacks for illegal actions.

**Conformance** (`test_conformance.py`, runs once `evaluate` exists): 300 random hands, with random legal actions including min/max raises and
0/all-in bids. Both engines run in lockstep, and every state field and the final deltas must match. Checked during setup on
20,000 hands with eval7 standing in for the evaluator: all matched.

### 5.2 Local runner (`engine/match.py`, implemented)
- Seats swap every hand, as in the official engine. Hand *h* uses `shuffled_deck(root_seed, h)`.
- Illegal actions get the official fallback and are counted per bot. A correct bot has zero.
- Thinking time is measured per bot. With `GameConfig(enforce_clock=True)`, a bot that is out of time gets the fallbacks.

### 5.3 Official engine path (implemented)
`scripts/build_mit_bot.sh <name>` assembles `build/mit_bots/<name>/`: the official skeleton copied from `external/`
(not committed, since it has no license file), `bots/mit_player.py`, and a `commands.json` that uses this project's `.venv`.
`experiments/run_official_match.py A B` runs the official `engine.py` with a generated config and parses the final bankrolls.
Smoke test: random vs. check_call for 200 hands, with 0 illegal actions.

---

## 6. Evaluation layer (`eval/`) and the time budget

> **Status (2026-12-07):** §6–§8 describe the first design sketch. The implemented strategy follows
> [auction-pokerbot-strategy-tdd.md](auction-pokerbot-strategy-tdd.md), whose Appendix A lists every
> deviation; §11 below maps each module to its TDD section and tests.

### 6.1 Hand evaluator (implemented: `eval/hand_eval.py`)
- Rank encoding `category << 20 | five 4-bit rank nibbles`. Higher is better; equal means a split.
- Handles 5–8 cards (2 or 3 hole + 5 board), numba-compiled; checked against brute force over all 2,598,960
  five-card hands (7,462 distinct values, canonical category counts) and against eval7.

### 6.2 Equity (implemented: `eval/equity.py`)
Monte Carlo rollouts against a weighted range, either side holding 3 cards, with common random numbers for
$e_W, e_L, e_T$. Measured speed: `results/bench_equity.csv`.

### 6.3 Time budget [Design]
| Quantity | Budget | Why |
|---|---|---|
| Whole match | 30 s per 1000 hands | official clock |
| Per hand | target ≤ 20 ms (`BotFlags.target_s_per_hand`) | leaves headroom for Python and socket overhead |
| Preflop | table lookup, ~0 ms | `experiments/build_preflop_table.py`, 169 classes |
| Auction + 3 postflop streets | ~5 ms each → ~2k rollouts each at ≥ 100k rollouts/s | why the 100k/s target is a requirement |
| Adaptive | `rollout_budget` scales rollouts by time left / hands left (implemented) | never time out |
| numba JIT | compile at import or in `new_match`, not inside the first decision | the first call can take seconds |

---

## 7. Strategy (`strategy/`)

### 7.1 The auction [Derived]
Let $P$ be the pot entering the auction, $b$ my bid, $q$ the opponent's bid, and $e_w, e_l, e_t$ my showdown equity
if I win, lose or tie the card. As a first model, assume the hand then goes to showdown with no more betting.
**Auction payments go into the pot** (RULES.md §2), so:

| Outcome | Condition | My EV (net of what I paid at the auction) |
|---|---|---|
| win | $b > q$ | $e_w (P + q) - q$ |
| lose | $b < q$ | $e_l (P + b)$ |
| tie | $b = q$ | $e_t (P + 2b) - b$ |

Winning beats losing at price $q$ iff $q < q^\*$, where
$$q^\* = \frac{P\,(e_w - e_l)}{1 - e_w + e_l}.$$
- Bidding $q^\*$ is the no-information **threshold bid** (`threshold_bid`).
- It differs from Vickrey [Canon, Vickrey 1961]: truthful bidding is *not* dominant here. When I lose, the opponent pays
  **my** bid into a pot I still hold $e_l$ of.
- So with a belief about $q$, the best response is to bid *just under* an overbidding opponent's bid. That's price pushing.
  `optimal_bid` maximizes the expected EV over sampled $q$. Only values at or next to the opponent's possible bids can be
  optimal, so the search is cheap. `test_auction.py` pins this: against a constant bid of 20 > $q^\* = 13.3$, the best
  response is 19.
- **Equities with common random numbers** [Canon, variance reduction]: sample (villain hand, both candidate extra cards,
  turn, river) once, and score win, lose and tie on the same sample.
- **Limits:** the showdown-only model undervalues the card when more betting follows (implied odds). Measure that against
  realized EV in the logs before adding a correction factor [Heuristic].

### 7.2 Betting (implemented per strategy TDD §12)
Start simple and measurable: equity vs. pot odds (`continue_cost / (pot + continue_cost)`) with a value-raise threshold
and pot-fraction sizing (`BettingParams`). The opponent's third card changes their range. `opp_n_hole` is public, so
equity rollouts give the villain 3 cards when they won or tied the auction.

### 7.3 The composable bot (`strategy/bot.py`, orchestration implemented)
`BotFlags.auction` ∈ {`zero`, `threshold`, `belief`} defines the ablation ladder `eq` → `eq+threshold` → `eq+threshold+opp`.

---

## 8. Opponent modeling (`opponents/model.py`)

- **Data (recording implemented):** for every auction, the spot (flop, pot, our hole) and both bids. The opponent's
  hole cards are added when the hand reaches showdown.
- **Bid model (implemented as `OpponentModel.bid_distribution`, strategy TDD §13.2):** samples of the opponent's bid in this spot. Steps:
  1. their raw bid history;
  2. bid/pot conditioned on board texture (paired, monotone, connected);
  3. conditioned on their likely holding, learned from showdown data.
- **Censoring:** showdown hands are a biased sample (folded hands are never seen). Say so in the write-up.
- **`villain_range`:** None (uniform) in v1. Bids leak information: a large bid suggests a draw, or a hand that improves
  a lot with a 3rd card. This is the natural v2.
- **Cold start:** below `min_records` auctions the bot uses the threshold bid.

---

## 9. Measurement (`tournament.py`, `stats.py`, implemented)

- **Duplicate deals** [Canon, duplicate poker]. Each pairing plays the same decks twice with the seats swapped, using fresh
  bot instances. A's score per deck is the mean of its two chip deltas, which cancels most of the luck of the cards.
- **Units:** bb/100 hands with a Student-t 95% CI. `summarize` reports the duplicate CI half-width next to the naive one,
  so the variance reduction is measured, not assumed.
- **Sample size:** heads-up NLHE has a per-hand standard deviation of tens of big blinds. With σ ≈ 40 bb/hand, one
  1000-hand match has a 95% half-width ≈ 1.96 × 40/√1000 ≈ 2.5 bb/hand = **250 bb/100**. A single official match is noise.
  Use ≥ 10k duplicate decks locally, and many official matches (aggregated) for the GTO Wizard benchmark. Measure σ and
  report it.
- **Fairness:** every ablation row plays the same `(root_seed, hand)` decks against the same field.

## 10. Benchmark vs. GTO Wizard (milestone 5)

- Build with `scripts/build_gtowizard.sh` (C++, MIT license). The bot directory is `external/mitpoker-2024/csrc`.
- Play through the official engine only (`run_official_match.py`). Their bot runs in C++, ours in Python, both under the same clock.
- Report: bb/100 ± CI over N matches, our clock usage (max/mean), and illegal-action count (must be 0).
- Also report how we do against their `simple_bots`. Our `opponents/baselines.py` mirrors them, so local and official
  numbers can be compared.

---

## 11. Implementation map

Every module is implemented; `APBOT_STRICT=1 uv run pytest` runs with no skips.

| Module | Strategy TDD § | Tests |
|---|---|---|
| `eval/hand_eval.py` | 5 | `test_hand_eval.py` |
| `eval/equity.py` (CRN) | 6 | `test_equity.py`, `experiments/bench_equity.py`, `equity_reference.py` |
| `strategy/clock.py` | 7 | `test_bot.py` (clock budget, 80% of the bank over a full match, 100k hands) |
| `eval/preflop_tables.py`, `strategy/preflop.py` | 8 | `test_preflop_tables.py` |
| `strategy/value_of_info.py`, `strategy/bidding.py` | 9 | `test_bidding.py` |
| `opponents/range.py` | 10 | `test_range.py` |
| `strategy/match.py` (lead lock) | 11 | `test_lead_lock.py` |
| `strategy/betting.py` | 12 | `test_bot.py` (legality of every ablation row) |
| `opponents/model.py`, `opponents/tracker.py` | 13 | `test_model.py`, `test_tracker.py` |
| `logs/hand_log.py` | 14 | `test_bot.py` |
| `strategy/params.py` (`Ablation`, `StrategyParams`) | 15–16 | — |
| `strategy/bot.py` | 3 | `test_bot.py` (integration, regression vs. A0) |
| `opponents/adaptive/` (adaptive opponents) | adaptive-opponents TDD | `test_adaptive.py`, `test_architecture.py` |
| `experiments/` | 19 | tune, ablation, run_tournament, plot_auction, leak_test, lambda_over_time, record_regression, official_benchmark, decompose_official, official_logs, diagnose_official, replay_official |

## 12. Open questions (answered by the experiments)
1. *How much do implied odds change the value of the card?* Against the passive local baselines, a lot: the tuning
   objective rises with μ up to the edge of every grid tried (14×). Against GTO Wizard it matters: μ = 1.8 gives
   +222 bb/100 all-in adjusted, μ = 4.2 to 14 give +515 to +601; μ = 4.2 is used (`results/official_tune.md`).
2. *Does our bid leak our hand?* No: a logistic regression predicts our flop category from our bid no better than the
   base rate, with or without noise (`results/leak_test.md`).
3. *Clock:* zero timeouts in 300 official matches (three runs of 80, then the 60-match v3 run); locally the final bot uses 4.5–16.5 s of the 30 s bank per match on
   an idle machine.
