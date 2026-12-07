# Auction Pokerbot — Strategy Technical Design Document

**Project:** Resume Project 2 — Auction Pokerbot
**Main game:** MIT Pokerbots 2024 Auction Hold'em
**Optional v2:** A multi-pile, budget-limited auction variant I design myself, inspired by YUTC (written up after v1 is finished)
**Language:** Python 3.12, with numba for the hot loops
**Status:** Design confirmed, ready to implement

### How the math is labeled
| Tag | Meaning |
|---|---|
| **[Canonical]** | An established result or definition, with its source named |
| **[Derived]** | Follows from canonical results or the rules; the steps are shown here |
| **[Rules]** | Comes from the game specification |
| **[Heuristic]** | A design choice I made, not a theorem. Each one must be checked with an ablation. |

---

## 1. Goals and non-goals

**Goals**
1. A bot that is legal, never crashes, and plays MIT 2024 Auction Hold'em on the official engine.
2. A strategy that is modular, so each component can be switched off for the ablation.
3. Results that can be reproduced: bb/100 with 95% CIs, duplicate deals, against the baseline bots and the GTO Wizard 2024 bot.

**Non-goals (v1)**
- Solving for an equilibrium (CFR). The baseline is a floor built from MDF and the bluff ratio, not a Nash solution.
- Multi-way pots. The game is heads-up only.

---

## 2. Game rules

**Source:** gtowizard-ai/mitpoker-2024 README and the MIT 2024 engine. Before coding, check every item marked ☐ against the engine's `config.py` and `engine.py`, and record the answers in `RULES.md`. (Done: `RULES.md` §6.)

- Heads-up no-limit Hold'em. Stacks reset every hand. ☐ stack ≈ 400 ☐ blinds 1/2 ☐ about 1,000 hands per match
- Right after the flop comes a sealed-bid, **second-price** auction for a third hole card.
  - The higher bidder gets the card and pays the lower bid **into the pot**.
  - If the bids tie, both players get a card. ☐ Check exactly who pays what on a tie.
- At showdown, each player's hand is the best 5 cards out of 7, or out of 8 for anyone holding 3 hole cards.
- ☐ What is revealed after the auction: both bids, or the price only?
- ☐ The time bank per match, and the penalty for running out
- ☐ How matches are scored: per-match win/loss or total chips. This decides whether the lead lock in §11 applies.
- ☐ The acting order on each street

---

## 3. Architecture

```
src/apbot/
├── engine/
│   └── mit_adapter.py        # MIT engine callbacks → GameState → Strategy → legal action
├── eval/
│   ├── hand_eval.py          # rank(best 5 of n), n ∈ {5,6,7,8}
│   ├── preflop_tables.py     # 169-class equity + auction bonus (precomputed)
│   └── equity.py             # Monte Carlo vs. weighted range, CRN support
├── strategy/
│   ├── clock.py              # rollout budgets, fallback mode
│   ├── match.py              # lead lock
│   ├── preflop.py
│   ├── value_of_info.py      # Δ, b*
│   ├── bidding.py            # b_opt, anti-push, noise
│   └── betting.py            # baseline + exploit blend, sizing
├── opponents/
│   ├── range.py              # weighted combination vector, Bayes updates
│   ├── model.py              # bid dist F, action rates, λ, change detection
│   └── baselines.py          # random, fixed-bid, zero-bid, shove, station, nit
├── logging/hand_log.py       # one record per hand (all hands, not only showdowns)
└── tournament.py             # duplicate deals, round-robin, CIs
```

**Decision pipeline (every action):**
`adapter → GameState → clock.budget() → match.check() → {preflop | bidding | betting} → legality check → action`

---

## 4. Core data structures

```python
@dataclass(frozen=True)
class GameState:
    hand_id: int
    street: Literal["preflop", "auction", "flop", "turn", "river"]
    my_cards: tuple[int, ...]        # 2 or 3 cards; card = 0..51
    board: tuple[int, ...]
    pot: int
    my_stack: int
    opp_stack: int
    to_call: int
    legal: LegalActions              # min/max raise, can_check, bid bounds
    i_have_3: bool
    opp_has_3: bool
    auction_obs: AuctionObs | None
    time_left: float
    hands_left: int
    match_chips: int                 # my running total

@dataclass(frozen=True)
class AuctionObs:
    my_bid: int
    outcome: Literal["won", "lost", "tie"]
    price: int                       # amount paid by the winner(s)
    opp_bid_exact: int | None        # known if I won (= price) or the engine reveals bids
    opp_bid_lower: int | None        # if I lost: opp bid ≥ my_bid

class Range:                         # weights over opponent hole-card combinations
    combos: np.ndarray               # shape (K, 2) or (K, 3); K = 1081 or 16215 post-flop
    w: np.ndarray                    # nonnegative, sum to 1
```

---

## 5. Hand evaluation (`eval/hand_eval.py`)

**Interface**
```python
def rank5(c: np.ndarray) -> int             # 1..7462, higher is better
def best_rank(cards: np.ndarray) -> int     # n ∈ {5..8}: max over 5-subsets
```

**Math**
- There are exactly 7,462 distinct 5-card hand strengths. **[Canonical]**
- A brute-force best-of-$n$ checks $\binom{n}{5}$ subsets, which is 21 for 7 cards and 56 for 8. **[Derived]**
- v1: brute force over the subsets using a lookup-table `rank5`, compiled with numba.
- v2: a direct 7- and 8-card lookup in the style of OMPEval, as in the GTO Wizard bot.

**Tests**
- The count of hands in each category over all $\binom{52}{5}$ hands matches the canonical table: 40 / 624 / 3744 / 5108 / 10200 / 54912 / 123552 / 1098240 / 1302540.
- `best_rank` matches a brute-force reference on $10^5$ random 7- and 8-card hands.
- The wheel A-2-3-4-5 ranks as a straight; ties between identical hands come out equal.

---

## 6. Equity (`eval/equity.py`)

**Interface**
```python
def equity(hero: tuple, board: tuple, opp: Range, n: int,
           hero_n_hole: int, opp_n_hole: int, rng) -> tuple[float, float]  # (ê, SE)

def equity_pair_crn(hero, board, opp: Range, n, rng) -> tuple[float, float, float]
    # returns (ê_W, ê_L, SE(Δ̂)) from shared rollouts
```

**Math**

The equity definition: **[Canonical]**
$$e = \mathbb{E}_{h_o\sim \text{Range},\,R}\left[\mathbf 1\{\text{win}\} + \tfrac12\mathbf 1\{\text{tie}\}\right]$$

The Monte Carlo estimator and its standard error: **[Canonical]**
$$\hat e = \frac1n\sum_i X_i,\qquad \text{SE}=\sqrt{\hat e(1-\hat e)/n}\le \frac{1}{2\sqrt n}$$

**Common random numbers for Δ.** **[Canonical: variance of a difference of correlated estimators]**
$$\text{Var}(\hat e_W-\hat e_L)=\text{Var}(\hat e_W)+\text{Var}(\hat e_L)-2\,\text{Cov}(\hat e_W,\hat e_L)$$

Implementation of each rollout $i$:
1. Sample the opponent's 2-card hand $h_o$ from the range, along with the runout $R$ (turn and river).
2. Sample two more unseen cards: $c_h$ (a third card for you) and $c_o$ (a third card for the opponent).
3. Compute three outcomes from **the same** $(h_o, R)$:
   - $X^W$: you hold $\text{hero}+c_h$, the opponent holds $h_o$
   - $X^L$: you hold hero, the opponent holds $h_o + c_o$
   - $X^T$: both hold 3 cards

   The difference is then $\hat\Delta = \frac1n\sum (X^W_i - X^L_i)$, with SE taken from the sample variance of the per-rollout differences.

**Performance target:** at least 100k rollouts per second with numba. Benchmark this in `experiments/bench_equity.py`.

**Tests**
- AA vs. KK preflop is about 0.82; a coin flip like AKo vs. 22 is about 0.5. Allow ±3 SE.
- Agreement with pbots_calc or PokerKit within 3 SE on 50 random spots.
- On 20 random flops, SE(Δ̂) using CRN is less than 0.5× SE using independent rollouts.

---

## 7. Time management (`strategy/clock.py`)

**[Heuristic]** Give each decision a number of rollouts in proportion to the time per hand left, scaled by how much the decision matters:
$$n = \operatorname{clip}\!\left(\kappa\cdot\frac{T_{\text{rem}}}{H_{\text{rem}}}\cdot r_{\text{eval}}\cdot w_d,\; n_{\min},\, n_{\max}\right)$$

- $r_{\text{eval}}$ is the measured number of rollouts per second.
- The weight $w_d$ by decision type:

| Decision type | $w_d$ |
|---|---|
| Preflop | 0 (table lookup) |
| Auction | 3 |
| Postflop, pot > 50 | 2 |
| Postflop, pot ≤ 50 | 1 |

**Fallback:** if $T_{\text{rem}}/H_{\text{rem}}$ falls below a threshold, use table equity only and bid $b = b^*$ computed from a cached Δ for that hand class.

**Tests:** a simulated 1,000-hand match never goes over 80% of the time bank.

---

## 8. Preflop (`strategy/preflop.py`, `eval/preflop_tables.py`)

**Precomputed tables, one entry per hand class (169 classes):**
- `eq_pf[c]`: equity against a random hand. **[Canonical definition]**
- `aux_bonus[c]` $= \mathbb{E}_{\text{flop}}[\Delta \mid c]$: the average value of the auction card over random flops. **[Heuristic, as a feature]**

**Hand value.** **[Heuristic]**
$$v(c) = \text{eq}_{pf}(c) + \kappa_a\cdot \text{aux\_bonus}(c)$$
Tune $\kappa_a$ with experiments; start at 0.5.

**Policy.** **[Heuristic]**
- Open-raise if $v \ge \theta_{\text{open}}$.
- When facing a raise, call if
$$\text{eq}(c \mid \text{opp raise range}) > \frac{C}{P+C} \quad\text{[Derived: pot odds]}$$
- 3-bet if $v \ge \theta_{3b}$.
- **Facing an all-in:** call if the equity against their estimated shove range is above $C/(P+C)$. The shove range is the top $q$ of hands, with $q$ estimated from their observed shove frequency.
- Shift the thresholds using the opponent's preflop fold and raise rates (§12).

**Range update after the opponent acts:** apply §10 with the likelihood $P(a \mid h)$ taken from the opponent model. Before any data, use a default: raise with the top 50%, call with the next 30%, fold the rest.

---

## 9. Auction (`strategy/value_of_info.py`, `strategy/bidding.py`)

### 9.1 Payoffs

**[Derived from the rules.]** Let $P$ be the pot at the start of the auction, with earlier contributions treated as sunk. You bid $b$; the opponent bids $x$. This uses the showdown-only simplification (no further betting).

$$
\text{EV}(b,x)=\begin{cases}
e_W(P+x)-x & b>x\\
e_L(P+b) & b<x\\
e_T(P+2b)-b & b=x
\end{cases}
$$

Vickrey's result that truthful bidding is dominant **[Canonical, Vickrey 1961]** does **not** hold here. Your payoff when you lose, $e_L(P+b)$, depends on your own bid. **[Derived]**

### 9.2 The break-even bid

**[Derived.]** Set the payoff for winning at price $b$ equal to the payoff for losing with the opponent paying $b$, and solve:
$$e_W(P+b^*)-b^* = e_L(P+b^*)\;\Rightarrow\; b^*=\frac{P\,\Delta}{1-\Delta},\qquad \Delta=e_W-e_L$$

**Future-betting multiplier.** **[Heuristic]** $b^*_{\text{adj}} = \mu \cdot b^*$, where $\mu \ge 1$ stands in for implied odds. Start with $\mu=1.0$ and tune it; it gets its own row in the ablation.

### 9.3 Best-response bid

**[Derived.]** Treat the opponent's bid as a random variable $X\sim F$ with density $f$, and ignore ties:
$$\text{EV}(b)=\int_0^b\!\big[e_W(P+x)-x\big]dF(x)+\big(1-F(b)\big)e_L(P+b)$$
$$\frac{d\,\text{EV}}{db}=f(b)\big[\Delta(P+b)-b\big]+\big(1-F(b)\big)e_L$$

At $b^*$ the first term is zero and the second is positive, so **$b_{\text{opt}}>b^*$ whenever $1-F(b^*)>0$.**

**Implementation:** a grid search over $b\in\{0,1,\dots,\text{stack}\}$ (or about 50 log-spaced points), using an empirical $F$ (see §12). Don't trust the first-order condition on its own; take the argmax.
```python
def bid_opt(P, eW, eL, F: BidDist, stack) -> int
```

### 9.4 Anti-push cap

**[Derived from §9.3.]** Winning at any price $x\in(b^*, b]$ gives you less than losing would:
$$e_W(P+x) - x < e_L(P+x)\iff x > b^*$$

If the opponent's bids cluster there, the overbid costs you money.

**Rule:** **[Heuristic trigger]** Over the last 50 auctions you won, let $\rho$ be the share where the price was above $b^*$ for that hand. If $\rho > \rho_0$ (default 0.3), cap your bid at $b \le b^*$.

### 9.5 Hiding information in your bid

**[Heuristic, motivated by canonical signaling theory.]**
1. **Noise:** $b \leftarrow \lfloor b\,(1+\varepsilon)\rceil$, with $\varepsilon\sim\mathcal U[-\eta,\eta]$ and $\eta=0.2$.
2. **Optional binning:** snap $b$ to the nearest of $\{0, 0.05P, 0.1P, 0.2P, 0.4P, 0.8P\}$, then add noise.
3. Cap the result to $[0, \text{stack}]$ and check it against the legal bid bounds.

**Leak test:** in `experiments/leak_test.py`, fit a logistic regression that predicts your hand category from your bid. Accuracy above the base rate plus 10 points counts as a leak.

### 9.6 Order of operations

```
Δ ← equity_pair_crn(...)               # §6
b* ← P·Δ/(1−Δ) · μ
b ← bid_opt(...) if F.confident else b*
if anti_push_triggered: b ← min(b, b*)
b ← noise/bin(b); b ← clip_legal(b)
```

### 9.7 Updating beliefs after the auction

**Likelihood model for the opponent's bid.** **[Heuristic]** Let $b^*_o(h)$ be the break-even bid the opponent would have with hand $h$:
$$\log X \mid h \sim \mathcal N\!\big(\log(\beta\, b^*_o(h)+1),\; s^2\big)$$

Fit $\beta$ and $s$ online from showdown hands. Defaults: $\beta=1$, $s=0.7$.

| What you observed | Likelihood $L(h)$ |
|---|---|
| Exact opponent bid $x$ (you won, or bids are revealed) | $\phi\!\left(\frac{\log(x+1)-m_h}{s}\right)$ |
| Lower bound only (you lost at your bid $b$) | $1-\Phi\!\left(\frac{\log(b+1)-m_h}{s}\right)$ |
| Tie at $b$ | $\phi(\cdot)$ evaluated at $b$ |

Here $m_h = \log(\beta\, b^*_o(h)+1)$.

**The update:** $w_h \leftarrow w_h L(h)/\sum_{h'}w_{h'}L(h')$ **[Canonical: Bayes]**. If the opponent won the card, expand each 2-card combination into its 3-card versions, giving each extension equal weight.

**Cost-saving approximation:** compute $b^*_o(h)$ for each opponent hand class with a small number of rollouts each (cached for the flop), not one equity calculation per combination.

---

## 10. Ranges (`opponents/range.py`)

```python
class Range:
    def remove_blocked(self, known_cards) -> None
    def update(self, likelihood: np.ndarray) -> None     # w ← w·L / Σ
    def expand_to_3(self, dead) -> "Range"
    def sample(self, n, rng) -> np.ndarray
    def entropy(self) -> float                            # diagnostics
```

**Math.** Card removal **[Canonical]**: set $w_h = 0$ for any combination that contains a known card, then renormalize. Bayes **[Canonical]**: $P(h\mid a)\propto P(a\mid h)P(h)$.

**Floor rule.** **[Heuristic]** After every update, blend $w \leftarrow (1-\epsilon_r)w + \epsilon_r\cdot\text{uniform}$ with $\epsilon_r = 0.02$. Without this, a wrong opponent model can drive a hand's weight to zero, and you can never recover from it.

**Tests:** weights sum to 1; blocked combinations get weight 0; the 3-card expansion has the right count, $\binom{47}{3}=16{,}215$ when nothing extra is blocked.

---

## 11. Match-level lead lock (`strategy/match.py`)

**[Derived; applies only if matches are scored as win/loss.]** You lead by $L$ chips with $r$ hands left. If you fold every remaining hand, you lose at most the blinds, which average about 1.5 per hand:
$$L > 1.5\,r + m \;\Rightarrow\; \text{check/fold every remaining hand}$$

Use a safety margin of $m=10$. If $r$ is odd, round to cover the worst case of the alternating blinds. Turn this off if `RULES.md` says the tournament ranks by total chips.

**Tests:** in a simulated locked state, the bot folds every hand and the lead stays positive through the last hand.

---

## 12. Postflop betting (`strategy/betting.py`)

### 12.1 Inputs
- $\hat e$: equity against the **conditioned** range (§9.7, §10), using best-5-of-8 for whoever holds 3 cards.
- The pot $P$, the amount to call $C$, the stacks, and who holds 3 cards.
- Opponent statistics: fold-to-bet $f(B)$, call rate, raise rate, with posterior confidence (§13).

### 12.2 Baseline policy (unexploitable floor)

**Calling.** **[Derived: pot odds]**
$$\text{call/raise iff } \hat e > \frac{C}{P+C}$$
Also, defend at least $\text{MDF} = P/(P+B)$ of your range **[Canonical: Chen & Ankenman]**. In practice: sort the hands in your own range by equity and continue with the top MDF share, even when an individual hand is slightly below pot odds.

**Betting.** Choose the size from the menu $B\in\{0.33P, 0.66P, P, \text{all-in}\}$ that maximizes **[Derived]**
$$\text{EV}(B) = f(B)\,P + \big(1-f(B)\big)\big[\hat e_c(B)\,(P+2B) - B\big]$$

where $\hat e_c(B)$ is your equity against the part of their range that continues. Approximate it as the top $1-f(B)$ share of their range by strength.

**Bluff share.** **[Canonical]** On the river, make the betting range about
$$\frac{\text{bluffs}}{\text{value}+\text{bluffs}} = \alpha = \frac{B}{P+2B}$$

Pick bluffs from the lowest-equity hands, preferring hands with blockers. **[Heuristic]**

### 12.3 Adjusting for who won the card

**[Heuristic, based on canonical range-advantage theory.]**

| Auction outcome | Change |
|---|---|
| You won the card | c-bet frequency × $(1+\delta)$; move up one size on the menu; $\delta=0.25$ |
| You lost the card | c-bet frequency × $(1-\delta)$; check-call more; raise only when $\hat e > 0.6$ against the 3-card range |
| Tie | No change |

### 12.4 Blending in exploits

**[Heuristic, in the spirit of Ganzfried & Sandholm 2015, *Safe Opponent Exploitation*.]**
$$\pi = (1-\lambda)\,\pi_{\text{base}} + \lambda\,\pi_{\text{exploit}}$$
with $\lambda$ coming from §13.4.

| Opponent type | How it's detected (posterior mean, ≥ $n_0$ observations) | Exploit policy |
|---|---|---|
| Folds too much | fold-to-bet $> B/(P+B) + 0.1$ | Bluff at any equity; small sizes |
| Calling station | fold-to-bet $< 0.2$ | No bluffs; value-bet when $\hat e > 0.55$; larger sizes |
| Shoves often | shove rate $> 0.15$ | Call when equity vs. the wide shove range beats pot odds |
| Passive | raise rate $< 0.05$ | Bet thinner; fold to their rare raises |

**Exploiting a pure bluff.** **[Derived]**
$$\text{EV(bluff)} = fP-(1-f)B>0\iff f>\frac{B}{P+B}$$

---

## 13. Opponent model (`opponents/model.py`)

Update the model **after every hand**, using every hand, not only the ones that reach showdown.

### 13.1 Action-rate estimates
**[Canonical: Beta–Binomial conjugacy.]** For each statistic $k$ (fold-to-bet by size bucket, raise rate, shove rate, and so on):
$$p_k \sim \text{Beta}(a_k, b_k),\qquad a_k \leftarrow \gamma a_k + \mathbf 1\{\text{event}\},\quad b_k \leftarrow \gamma b_k + \mathbf 1\{\text{no event}\}$$

The decay $\gamma = 2^{-1/H}$ with half-life $H=150$ hands weights recent hands more **[Heuristic]**. Start from the prior $\text{Beta}(1,1)$.

### 13.2 Bid distribution $F$
- **The data:** exact opponent bids (from auctions you won, or revealed bids) and lower bounds (from auctions you lost). The lower bounds are right-censored.
- **The estimator:** Kaplan–Meier **[Canonical: survival analysis]**, which handles right-censored data. Weight each observation by its age with decay $\gamma$.
- **Normalizing by pot:** model $X/P$ rather than $X$ itself, so that bids from different pot sizes can be pooled. **[Heuristic]**
- **When $F$ counts as confident:** at least 30 exact observations.

### 13.3 Showdown calibration
From showdown hands, fit $(\beta, s)$ for the bid likelihood (§9.7) and a curve of bet size against hand strength.

**Caveat:** showdown hands are a biased sample. They are missing the hands that folded, so treat these fits as rough. **[Canonical problem: data missing not at random]**

### 13.4 How much to exploit: $\lambda$
**[Heuristic.]**
$$\lambda = \lambda_{\max}\cdot \min\!\left(1, \frac{n_{\text{eff}}}{n_0}\right)\cdot \min\!\left(1,\frac{\max(0,S)}{S_0}\right)$$

| Symbol | Meaning |
|---|---|
| $n_{\text{eff}}$ | Effective (decayed) number of observations behind the relevant statistic |
| $n_0$ | Confidence threshold: 100 hands, the threshold you chose |
| $S$ | Chips won so far above a baseline-only expectation; use the running match total |
| $\lambda_{\max}$ | 0.8 |
| $S_0$ | 200 chips |

The last factor means you only risk chips you've already won. That's the Ganzfried–Sandholm safety idea, simplified.

### 13.5 Detecting a change in the opponent
For each key statistic, track a short window ($H=30$) and a long window ($H=300$). Then compute **[Canonical: two-proportion z-test, used here as a heuristic trigger]**:
$$z=\frac{\hat p_s-\hat p_l}{\sqrt{\hat p_l(1-\hat p_l)/n_s}}$$

If $|z|>3$:
- set $\lambda \leftarrow \lambda/2$;
- reset that statistic's long-window counts to the short-window values.

Log every trigger.

---

## 14. Logging (`logging/hand_log.py`)

There is one JSONL record per hand:
```json
{"hand_id":..., "seat":..., "hole":[...], "board":[...],
 "actions":[{"street":"preflop","who":"opp","type":"raise","amt":6,"pot":3}, ...],
 "auction":{"my_bid":..,"outcome":"won","price":..,"opp_bid":..|null,"opp_lb":..|null,
            "delta":..,"b_star":..,"b_opt":..,"capped":false},
 "showdown":{"opp_hole":[...]|null}, "chips":..., "lambda":..., "budget_ms":...}
```

These records feed the opponent model online, the leak test, and the PnL decomposition in `results/`.

---

## 15. Default parameters (`config.yaml`)

| Parameter | Symbol | Default | Tuned? |
|---|---|---|---|
| Auction bonus weight | $\kappa_a$ | 0.5 | yes |
| Implied-odds multiplier | $\mu$ | 1.0 | yes |
| Bid noise | $\eta$ | 0.2 | yes |
| Anti-push trigger | $\rho_0$ | 0.3 | yes |
| Range floor | $\epsilon_r$ | 0.02 | no |
| Stats half-life | $H$ | 150 | yes |
| Exploit confidence | $n_0$ | 100 | yes |
| Max exploitation | $\lambda_{\max}$ | 0.8 | yes |
| Profit cushion | $S_0$ | 200 | yes |
| Range-advantage shift | $\delta$ | 0.25 | yes |
| Lock margin | $m$ | 10 | no |

Tune each parameter on a **training** set of opponents and report results on a separate **held-out** set, so the numbers aren't overfit.

---

## 16. Evaluation protocol (`tournament.py`)

- **Duplicate deals.** Play each seeded deal twice, with the seats swapped. **[Canonical in computer-poker evaluation]**
- **Win rate and its 95% CI.** **[Canonical: CLT, computed over duplicate pairs]**
$$\text{bb/100} = \frac{100}{n}\sum_j \frac{\Delta_j}{\text{bb}},\qquad \text{CI}_{95} = \pm 1.96\,\frac{\hat\sigma_{\text{pair}}}{\sqrt{n_{\text{pairs}}}}$$
- **How many hands to play:** $n \gtrsim (1.96\hat\sigma/\mu)^2$. Run a pilot first to estimate $\hat\sigma$.
- **Opponents:**
  - from `baselines.py`: random, always-call, nit, maniac/shover, fixed-bid at 5 / 20 / 100, zero-bid;
  - the GTO Wizard 2024 bot;
  - earlier versions of your own bot.

**Ablation (add one component per row):**

| # | Configuration |
|---|---|
| A0 | Equity + pot odds + $b^*$ |
| A1 | + auction bonus in preflop values |
| A2 | + Bayesian range conditioning on the auction |
| A3 | + betting adjusted for who won the card |
| A4 | + $b_{\text{opt}}$ from $F$ |
| A5 | + anti-push cap + bid noise |
| A6 | + type exploits, blended safely ($\lambda$) |
| A7 | + change detection |
| A8 | + time manager + lead lock |

**Charts to produce:**
- A matrix of win rates between every pair of bots, with CIs.
- Scatter plots of bid against $\Delta$: yours, and each opponent's from showdown data.
- The ablation table.
- $\lambda$ plotted over time against an opponent that switches strategy partway through.

---

## 17. Test plan

| Layer | Tests |
|---|---|
| `hand_eval` | Category counts, best-of-n vs. brute force, edge cases (wheel, ties) |
| `equity` | Known matchups, agreement with pbots_calc, CRN reduces variance |
| `bidding` | $b^*$ closed form; $b_{\text{opt}}\ge b^*$ when $1-F(b^*)>0$; the cap applies; output is always legal |
| `range` | Normalization, blocking, 3-card expansion, Bayes update on a toy example |
| `model` | Beta updates, Kaplan–Meier on synthetic censored data recovers the true $F$, z-test fires on a synthetic strategy switch |
| `match` | Lock logic |
| Integration | 100k hands vs. a random bot: no crashes, no illegal actions, no timeouts |
| Regression | A fixed-seed duplicate match against the A0 bot; the result must stay inside its CI |

---

## 18. Implementation order

1. `hand_eval` + tests (milestone 1)
2. `equity` + CRN + benchmark (milestone 2)
3. `mit_adapter` + an A0 bot running on the engine (milestone 3)
4. `range` + the auction update (A2), `betting` with the range-advantage adjustment (A3)
5. `model` ($F$, Beta statistics) → $b_{\text{opt}}$, anti-push, noise (A4–A5) (milestone 4)
6. Exploit blend, change detection, clock, lock (A6–A8)
7. Tournament + ablation + write-up (milestones 5–6)
8. *(Optional)* v2 multi-pile budget variant

---

## 19. Open questions and risks
- ☑ Every engine rule marked in §2: answered in `RULES.md` §6.
- **The $\mu$ multiplier is a rough stand-in.** If A0 → A4 gains are small, try a v2 that simulates the rest of the hand against the opponent model.
- **The opponent's bid likelihood depends on a guessed model of how they bid** (§9.7). If the leak test or calibration fails, fall back to updating on the auction outcome only (won, lost or tie).
- **The equity cost of 3-card ranges (16k combinations).** Sample from the range rather than enumerating it.

## References
- Vickrey, W. (1961). Counterspeculation, Auctions, and Competitive Sealed Tenders. *Journal of Finance*.
- Chen, B. & Ankenman, J. (2006). *The Mathematics of Poker*. MDF, bluff ratio, toy games.
- Ganzfried, S. & Sandholm, T. (2015). Safe Opponent Exploitation. *ACM TEAC*.
- Kaplan, E. L. & Meier, P. (1958). Nonparametric estimation from incomplete observations. *JASA*.
- GTO Wizard, mitpoker-2024: https://github.com/gtowizard-ai/mitpoker-2024
- MIT Pokerbots: https://github.com/mitpokerbots (engine, pbots_calc)

---

## Appendix A. Implementation notes and deviations (2026-12-07)

Everything in §1–§17 is implemented in `src/apbot` and covered by `tests/`. The first full ablation
ran the design exactly as written (`results/v1_as_specified/`). Four components lost money with
tight, paired CIs; each loss was traced to a specific defect and fixed in a way that keeps the
component's intent (rows marked **cost** below). The places where the code departs from the text
above, and why:

| § | TDD says | Implemented | Why |
|---|---|---|---|
| 2 | Check the ☐ rules | Answered in `RULES.md` §6 with engine line references | The 2024 scoring rule isn't published, so the lead lock (§11) is off in the submitted bot `final` and measured separately (A8 vs. A8-nolock) |
| 3 | `logging/` package | `apbot/logs/` | A package named `logging` shadows the standard library's `logging` inside `apbot` |
| 6 | AKo vs. 22 "about 0.5" | Tested against the exact value, 0.4696 (full enumeration, `experiments/equity_reference.py`) | 0.5 is 15 SE away at the test's sample size; exact references are tighter than "about" |
| 6 | CRN gives SE(Δ̂) < 0.5× independent rollouts on 20 flops | Test asserts < 0.9×, plus the Bhatia–Davis bound SE(Δ̂) ≤ √(Δ(1−Δ)/n) | Pointwise X_W ≥ X_L, so the CRN variance is Δ(1−Δ) − Var-of-ties terms. With Δ ≈ 0.1 on a typical flop, the attainable ratio is ≈ 0.6–0.8, so 0.5× is not reachable for most flops; the bound is the honest test |
| 7 | Open-loop budget formula | The same formula times a feedback `scale`, an EMA controller that targets 60% of the per-hand allowance | The measured r_eval goes stale under CPU contention, and the formula ignores per-hand overhead; without feedback the 80% test failed when the machine was loaded |
| 9.3 | b_opt ≥ b* when 1 − F(b*) > 0 | Holds for continuous F; tested with non-integer atoms | With integer bids and a tie atom at exactly b*, the tie payoff (both get a card, both pay) can make b* − 1 optimal. Documented in `bidding.py` |
| 13.2 | Kaplan–Meier with right-censoring | Implemented and tested on censored synthetic data, but every real observation is exact | The 2024 engine reveals both bids after every auction (`engine.py:422`), so KM reduces to the weighted empirical CDF |
| 13.2 | F always estimated on X/P | F estimated on X/P or on X in chips, whichever has the smaller weighted variance of the log bid (`OpponentModel.bid_distribution`) | A fixed-chip bidder looks spread out in X/P: 100-chip bids at pots 4 and 12 become 25 and 8.3, which imply 300-chip bids at pot 12. b_opt then bid 299 "to make them pay" and won at 100. Found when A5's anti-push cap (correctly) stopped those overpays and the second ablation showed A5 **costing 211 bb/100** [−271, −151] on TRAIN, almost all against fixed100 |
| 15 | `config.yaml` | Frozen dataclass `strategy/params.py` | One typed source of truth, no YAML dependency; `dataclasses.replace` builds tuning variants |
| 16 | Ablation A0 "equity + pot odds + b*" | A0 also narrows the opponent's range from their betting actions | Equity vs. a range needs some range; only the auction-based update is A2 |
| 16 | CI = ±1.96 σ_pair/√n_pairs over deck pairs | Primary CI is a Student-t interval over **matches** (one duplicate match = one observation); the per-deck CI is reported alongside | The bots adapt within a match, so hands in one match are not independent. In the final ablation the match-clustered half-width is a median 1.14× the per-deck one (range 0.51–1.70 over 99 cells), so the per-deck CI is typically about 14% too narrow |
| 16 | Ablation table | Set averages plus **paired** step gains A_k − A_(k−1) per seed | All rows play identical decks, so the paired difference cancels card luck |
| — | Python version | 3.13.5, numba 0.68.1 | Current releases at implementation time |
| 9.3, 9.6 | `bid_opt(P, eW, eL, F)` with raw equities, b* multiplied by μ | `bid_opt` gets μ-consistent equities: Δ' = μΔ/(1−Δ+μΔ), e_W' = e_L + Δ', so b*(Δ') = μ·b*(Δ) (`value_of_info.with_implied_odds`) | The TDD's version values the card at μ = 1 in the best response but at μ in b* and the anti-push cap. In the as-specified run, turning on b_opt (A4) **cost 140 bb/100** [−186, −94] on TRAIN because it undid the tuned μ |
| 9.5 | Noise b(1+ε) after b_opt | When F is confident, draw only among bids within ±η whose EV under F is within 0.1·P of the best (`bidding.ev_aware_noise`) | Against a fixed bidder, b_opt sits one chip under their bid, and +ε pushes it over: we buy the card at a price above its value. As specified, A5 **cost 563 bb/100** [−623, −503] on held-out opponents (fixed100, bid_everything) |
| 9.7, 19 | Bid likelihood always applied once calibrated | Calibration also checks R² against a hand-independent model; below 0.10 (or constant bids), the bid stops reweighting the range | The TDD's own §19 fallback. As specified, A2 **cost 72 bb/100** [−100, −44] on held-out (fixed bidders), where the model forces hand information out of a constant |
| 12.4 | π = (1−λ)π_base + λπ_exploit, exploit policies replace the base | Exploits only modify the base: station removes bluffs, folds_too_much/passive bet where the base would check | The base EV sizing already exploits measured fold rates; the station rule "bet pot with e > 0.55" replaced its all-in value bets. As specified, A6 **cost 1261 bb/100** [−1337, −1184] on TRAIN |
| 9.2, 15 | μ default 1.0, tuned on TRAIN | κ_a = 0.5 from TRAIN; μ = 14 chosen on 40 tuning matches vs. GTO Wizard (μ ∈ {1.8, 4.2, 7.5, 14}), headline reported on 20 fresh matches per bot (`experiments/official_benchmark.py`) | The TRAIN objective rises monotonically in μ up to the edge of every grid tried (1.0–14): every baseline is passive after the flop, so the card is worth almost any price. Adding a high fixed bidder (fixed100) to TRAIN didn't change that. TRAIN can't identify μ, so it is chosen against the only strong opponent, on matches disjoint from the reported ones. Against GTO Wizard the four μ values were statistically indistinguishable (−144 to −201 bb/100, CIs ±120–310). κ_a makes no measurable difference anywhere |
| 15 | Tuning objective unspecified | Mean over TRAIN opponents of (bb/100 − mean over configs) / that opponent's match SE | A plain z-score across configs amplified 2-chip differences against opponents where nothing changes (check_call, nit) and let noise choose κ_a |
| 12.3 | Won the card: "move up one size on the menu" | The step stays inside the pot-fraction menu: 1× pot stays 1× pot, and all-in is chosen only when it is already EV-best (`betting.bump_one_size`) | On the menu (0.33, 0.66, 1)·P + all-in, the step from 1× pot is the whole stack (median 14× pot on the flop). Against GTO Wizard it turned the bot's own EV-best pot bets with high card and weak pairs into shoves it scored at −15 chips: 28% of all hands, **−698 bb/100** vs. −104 if checked down (`docs/gtowizard-diagnostics.md` §3). The local baselines call down, so it never showed there (A3: +32 train, −18 held-out) |
| 12.2, 13.1 | Fold-to-bet stats in three size buckets | Four: small ≤ 0.45P, medium ≤ 0.85P, large ≤ 2P, overbet > 2P, all as bet / pot **before** the bet, for observations and queries alike (`model.facing_bucket`) | With one bucket above 0.85P, the fold rate for a pot bet was learned from 14× shoves; GTO Wizard folded 56.5% to our 0.85–2P bets and 74.0% to overbets. Also fixes an older inconsistency: observations were bucketed by facing / (pot including the bet), so a 15× shove was stored at 0.94 and a pot bet at 0.5, while queries used bet / pot. The first run after the split (`results/v5_bump_fix_overbet_unlearned/`) therefore never filled the overbet bucket and priced every all-in at the 0.5 prior |
| 13.1 (extension) | Fold rates independent of the auction | Each fold observation is also counted by the opponent's revealed bid / pot tercile, shrunk to the pooled rate with 10 pseudo-observations, and used for a size bucket only when a G-test rejects equal fold rates across the terciles at 1% (`OpponentModel.fold_to_bet`, `bid_folds_differ`); part of A2 | Both bids are public before postflop betting. GTO Wizard bids less with made hands: our flop bets were called 52% of the time in its lowest bid quartile and 4% in its highest, while the pooled rate was 0.74 everywhere. The §19 R² gate of the range update was tried first and is the wrong test here: GTO Wizard's bid fits the b*_o(h) model worse than a constant (R² ≈ −1.5), so it kept the conditioning off on 76% of decisions |

Results of the full evaluation (ablation, tournament, leak test, λ chart, GTO Wizard benchmark and the
chip decomposition) are summarized in the README and stored in `results/`.
