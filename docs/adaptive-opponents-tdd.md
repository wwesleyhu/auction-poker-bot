# Adaptive Opponent Suite — Technical Design Document

**Project:** Resume Project 2, extension of [`wwesleyhu/auction-poker-bot`](https://github.com/wwesleyhu/auction-poker-bot)
**Purpose:** Build opponents that **learn and adapt**, then measure how much of `final`'s edge survives against them.
**Status:** Implemented 2026-12-10 (`src/apbot/opponents/adaptive/`, `experiments/adversarial.py`, `experiments/ibr.py`, `tests/test_adaptive.py`); full runs and the README section pending. The opponents are built on the existing `Bot` protocol, tournament runner and statistics code. Appendix A lists every place the code departs from this text, and why.
**Language:** Python 3.13, reusing `apbot.eval` and `apbot.opponents.tracker`.

### How the math is labeled (same as the strategy design doc)
| Tag | Meaning |
|---|---|
| **[Canonical]** | An established result or definition, with its source named |
| **[Derived]** | Follows from canonical results or the rules; the steps are shown here |
| **[Rules]** | Comes from the game specification (see `RULES.md`) |
| **[Heuristic]** | A design choice, not a theorem; checked by the sanity tests in §10 |

---

## 1. Motivation

The README's limitations section sets out the problem. The +658 bb/100 against GTO Wizard comes from **exploitation**:
- GTO Wizard resets its ranges every hand and never learns across hands.
- Every local baseline is rule-based and doesn't adapt.

So nothing tested so far can push back. This suite answers one question:

> **How much of `final`'s edge holds up against opponents that learn about it during a match, and which of its components break first?**

It also gives three open items in the README something to test against:
1. **The "we won the card, we folded" leak (−113 bb/100).** This needs an opponent that raises over our bets on purpose (§6).
2. **A3 (betting adjusted for who won the card) costs chips locally** because no local bot punishes the c-bet rule. §6 punishes it.
3. **Change detection costs −106 bb/100** after a single scripted switch. §7 tests it against many switches at random times, including switches in bid level.

### Non-goals
- **Machine learning.** Everything here uses classical online learning: regression, Beta posteriors, multiplicative weights. The ML agents you're working on separately can join this suite later as new entries.
- **Replacing GTO Wizard as the headline benchmark.** This suite is a stress test, reported separately from the headline result.

---

## 2. Facts from the existing repo this design relies on

| Fact | Where | What it means for this suite |
|---|---|---|
| Both bids become public after the auction (`RoundView.bids`, `HandResult.bids`) | `core/types.py`, `RULES.md` | Every opponent sees `final`'s **exact** bid each hand. There are no censored observations, so plain regression works. |
| Opponent hole cards appear only at showdown (`HandResult.opp_hole`) | `core/types.py` | Adaptive bots face the same censoring that `final` does (§9 of the strategy doc). |
| Opponent actions are rebuilt from successive views by `HandTracker` | `opponents/tracker.py` | Reuse it. Don't write a second action reconstructor. |
| Strategy and opponent code can't import the engine (enforced by an import-graph test) | `tests/test_architecture.py` | The new bots live in `apbot/opponents/adaptive/` and follow the same rule. |
| 30 s clock per bot for the whole match | `RULES.md` | Adaptive bots must use cheap equity: tables, or few rollouts. |
| Tuning sets: TRAIN for tuning, HELDOUT for reporting | `registry.py` | Add a third set, **ADVERSARIAL**, which is never used for tuning (§11). |

---

## 3. Architecture

```
src/apbot/opponents/adaptive/
├── __init__.py
├── base.py            # AdaptiveBot: BaseBot + HandTracker + logging of internal state
├── features.py        # public-information features φ(view) (no hole cards of ours)
├── learners.py        # RLS regressor, Beta counters, EXP3 (pure, unit-testable)
├── sniper.py          # §4
├── pusher.py          # §5
├── counter_cbet.py    # §6
├── switcher.py        # §7 (generalizes baselines.SwitchingBot)
├── mirror.py          # §8
└── exp3_meta.py       # §9
experiments/
├── adversarial.py     # duplicate matches vs. the ADVERSARIAL set → results/adversarial.md
└── ibr.py             # §12 iterated best response (optional)
tests/
└── test_adaptive.py   # §10 sanity tests
```

**`AdaptiveBot` (base.py).** This wraps the plumbing every adaptive bot needs:

```python
class AdaptiveBot(BaseBot):
    tracker: HandTracker
    trace: list[dict]           # per-hand internal state (learned params, weights, regime)

    def new_hand(self, info, view): self.tracker.new_hand(view); ...
    def act(self, info, view) -> Action: ...          # subclass decides
    def hand_over(self, info, result):
        events = self.tracker.finish(result)          # opponent (= final's) actions this hand
        self.learn(info, result, events)              # subclass updates its learner
        self.trace.append(self.snapshot(info))
    def learn(self, info, result, events) -> None: ...
    def snapshot(self, info) -> dict: ...
```

`trace` is the ground truth for the diagnostics in §13, for example the switcher's true switch points and EXP3's weights over time.

**Use only public information.** The features in `features.py` use only the pot, board, street, stacks, revealed bids and past actions. Each bot's own hole cards are used only for its own hand strength. Test: `features.py` doesn't import `apbot.strategy`, so the adversaries can't accidentally read `final`'s internal state through shared modules.

**Built independently on purpose.** The adversaries **must not reuse** `OpponentModel` or `strategy/bidding.py`. If they share `final`'s code, they share its blind spots, and the stress test proves nothing. They may reuse `eval` (hand evaluation, equity, `delta_vs_random`) and `HandTracker`, because those are verified against exact enumeration and the true action log.

---

## 4. Sniper (`sniper.py`): best response to *our* bid, conditioned on public features

**What it tests:** how predictable `final`'s bids are, and the noise and binning in A5.

### Intuition
`final` learns the opponent's bid distribution as a single **marginal** distribution $F$ (after pot normalization). The sniper does something stronger: it predicts `final`'s bid **from this hand's public features**, such as pot size and board texture. With a sharper prediction it can win the card cheaply when it values the card, and set `final`'s price precisely when it doesn't.

`final`'s leak test found that its bid reveals nothing about its **hand category**. The sniper doesn't need that. It only needs the bid's **level** to be predictable from things it can see.

### Math

**Bid model.** **[Canonical: linear regression with recursive least squares (RLS) and a forgetting factor]**

Let $y_t=\log(1+X_t)$, where $X_t$ is `final`'s revealed bid on hand $t$. Model it as
$$y_t = \theta^\top \phi_t + \varepsilon_t,$$
with features
$$\phi_t=\big(1,\ \log(1+P_t),\ \text{paired},\ \text{monotone},\ \text{two-tone},\ \text{connectivity},\ \text{high-card},\ \text{auction-won share}\big).$$

The board-texture features are **[Heuristic]**. "Auction-won share" is the share of the last 50 auctions that `final` won.

The RLS update with forgetting factor $\lambda_f$ (default 0.99, so recent hands count more):
$$k_t=\frac{S_{t-1}\phi_t}{\lambda_f+\phi_t^\top S_{t-1}\phi_t},\quad \theta_t=\theta_{t-1}+k_t\,(y_t-\theta_{t-1}^\top\phi_t),\quad S_t=\frac{S_{t-1}-k_t\phi_t^\top S_{t-1}}{\lambda_f}$$

Start from $S_0 = 10^3 I$, $\theta_0=0$. Track the residual variance $\hat\sigma^2$ as an exponentially weighted average of the squared prediction errors.

**Predicted distribution.** **[Heuristic: log-normal]**
$$\log(1+X)\mid\phi \sim \mathcal N(\theta^\top\phi,\ \hat\sigma^2)\ \Rightarrow\ F_\phi(x)=\Phi\!\left(\frac{\log(1+x)-\theta^\top\phi}{\hat\sigma}\right)$$

**Sniper's own value of the card.** Use the same payoffs as strategy doc §9.1, from the sniper's side. Let $\Delta_s$ be its own value, computed cheaply with `delta_vs_random` against a uniform range. Then:
$$\text{EV}_s(b)=\int_0^{b}\big[e^s_W(P+x)-x\big]\,dF_\phi(x)+\big(1-F_\phi(b)\big)\,e^s_L\,(P+b)$$

The bid is the argmax over a 64-point grid on $[0, \text{stack}]$. **[Derived: this is the same best-response formula as `final`'s A4, with a conditional $F_\phi$ in place of the marginal $F$.]** It applies the implied-odds multiplier the same way `final` does, with $\mu_s=1.8$ (GTO Wizard's value), so the bot's only advantage is the sharper bid prediction.

**[Derived] What the sniper should gain.** By the law of total variance,
$$\operatorname{Var}(y) = \mathbb E[\operatorname{Var}(y\mid\phi)] + \operatorname{Var}(\mathbb E[y\mid\phi]).$$

The sniper's prediction error is the first term, plus estimation error. A marginal model's error is the whole left side. So the share of variance the sniper removes is roughly its out-of-sample $R^2$. **Report $R^2$ in `results/adversarial.md`:** a sniper with $R^2\approx0$ can't beat a marginal model, and a sniper with high $R^2$ is the one to worry about.

**Betting:** `MadeHandBot`'s postflop rules, unchanged. That keeps the auction as the only thing that differs, so its effect can be isolated.

**Cold start:** for the first 30 hands, bid $\mu_s\, b^*$.

### Interface
```python
class Sniper(AdaptiveBot):
    def __init__(self, mu: float = 1.8, forget: float = 0.99, warmup: int = 30, grid: int = 64): ...
```

---

## 5. Price pusher (`pusher.py`): makes `final` pay more for the card

**What it tests:** the A5 anti-push cap ($b \le b^*$ when the share $\rho$ of won auctions priced above $b^*$ exceeds $\rho_0$).

### Intuition
When the pusher doesn't want the card, it bids **just below** what it predicts `final` will bid. `final` still wins the card but pays nearly its full bid. That payment goes into a pot where the pusher still has equity $e_L$. The pusher also takes some risk on purpose: occasionally it wins a card it didn't really want.

### Math [Derived from strategy doc §9.1, as an objective the pusher chooses]

Use the same predicted distribution $F_\phi$ as the sniper (shared `learners.RLSBidModel`). Let $\Delta_s$ be the pusher's own value.
- **If $\Delta_s \ge \tau$:** it wants the card, so it bids like the sniper.
- **Otherwise:** it pushes. It picks its bid $b$ as the $q$-quantile of $F_\phi$:
$$b_{\text{push}} = F_\phi^{-1}(q) = \exp\!\big(\theta^\top\phi + \hat\sigma\,\Phi^{-1}(q)\big) - 1,\qquad q=0.25$$

**[Derived] Where its profit comes from.** The pusher's EV change from pushing, compared with bidding 0, given it loses the auction:
$$\Delta\text{EV}_{\text{push}}\approx \underbrace{(1-q)\,e^s_L\,b_{\text{push}}}_{\text{share of the price it forces}}\;-\;\underbrace{q\,\mathbb E\big[(x - \Delta_s(P+x))\mid x<b_{\text{push}}\big]}_{\text{cost of the cards it wins when it doesn't want them}}$$

Here $q$ is roughly the probability that its push bid is above `final`'s actual bid, so it wins the card.

**What should happen:**
- `final`'s **average price paid relative to its $b^*$** rises, and $\rho$ crosses $\rho_0$.
- The cap then triggers, and `final` bids less.
- The pusher's predictions then drift, so it pushes less.

Whether this settles down or cycles is an empirical question. Log both bots' bid levels for every hand (§13).

### Interface
```python
class Pusher(AdaptiveBot):
    def __init__(self, tau: float = 0.08, q: float = 0.25, mu: float = 1.8): ...
```

---

## 6. Counter-c-bet bot (`counter_cbet.py`): raises over our bets

**What it tests:** the README's next step #1 ("we won the card, we folded", −113 bb/100), A3's c-bet rule, and the fold-to-raise part of `final`'s defense.

### Intuition
After `final` wins the card, its betting is predictable: it bets the flop at about 1× pot. This bot learns how often `final` **folds to a raise** in that spot. If folding is frequent enough, raising becomes profitable even with junk hands.

### Math

**Fold estimate.** **[Canonical: Beta–Binomial]** Keep one estimate for each situation $c$ (who won the auction, street, size bucket of `final`'s bet):
$$\phi_c \sim \text{Beta}(1+F_c,\ 1+N_c-F_c),$$
where $F_c$ counts `final`'s folds to the bot's raises and $N_c$ counts its decisions facing a raise, using decayed counts (half-life 150, the same as `final`'s). Use the posterior mean $\hat\phi_c$ and the 20th percentile $\phi_c^{(0.2)}$.

**When a bluff-raise pays.** **[Derived: fold equity]** `final` has bet $B$ into a pot $P$. The bot raises to a total of $R$, so it risks $R$ and the pot before its raise is $P+B$:
$$\text{EV(raise)} \ge \phi\,(P+B) - (1-\phi)\,R \quad(\text{taking zero equity when called; a conservative lower bound})$$
$$\text{EV(raise)} > 0 \iff \phi > \frac{R}{P+B+R}$$

**Rule.** Raise when the **conservative** estimate clears the threshold, $\phi_c^{(0.2)} > R/(P+B+R)$. Choose $R$ from $\{2.5B, 3.5B, \text{all-in}\}$ to maximize $\hat\phi_c(P+B) - (1-\hat\phi_c)R + (1-\hat\phi_c)\,\hat e\,(\text{final pot})$, where $\hat e$ is its own equity from a quick 200-rollout Monte Carlo.

Using the 20th percentile rather than the mean stops the bot from raising on a few lucky folds. It's a standard lower-confidence-bound rule. **[Heuristic]**

**Exploration.** Until $N_c \ge 10$, raise with probability 0.3 in that situation, so the estimate gets data. **[Heuristic: ε-exploration]**

**Everything else:** `MadeHandBot` for betting, and $\mu b^*$ for the bid.

**Value-raises:** with two pair or better, always raise. This keeps its raising range from being pure bluffs, so `final` can't simply call every raise.

### Interface
```python
class CounterCbet(AdaptiveBot):
    def __init__(self, sizes=(2.5, 3.5, None), lcb_q: float = 0.2, explore: float = 0.3, n_explore: int = 10): ...
```

---

## 7. Switcher (`switcher.py`): changes at random times

**What it tests:** A7 change detection and λ shrinkage across a realistic mix of switches. The existing `station->nit@500` is a single scripted switch.

### Design
- **A pool of styles:** `check_call`, `nit`, `maniac`, `made_hand`, `fixed5`, `fixed100`, `bid_everything`, `sniper`.
- **When switches happen:** switch points follow a **geometric** distribution with hazard $h$. **[Canonical: a memoryless (Bernoulli) process for when changes occur]**
$$P(\text{switch after hand } t)=h,\qquad \mathbb E[\text{regime length}] = 1/h$$
Defaults are $h\in\{1/100, 1/250\}$, giving about 10 or 4 regimes per 1,000-hand match. The next style is drawn uniformly from the pool, excluding the current one.
- **Three variants, each a separate registry entry,** to separate the two parts of the opponent model:
  - `switch_bet`: the betting style changes but the bid stays fixed at 20;
  - `switch_bid`: the bid policy changes (`fixed5` ↔ `fixed100` ↔ `bid_everything`) while betting stays `made_hand`;
  - `switch_all`: both change.
- **Ground truth:** `trace` records each true switch hand. It's seeded, so duplicate matches see identical switch times from both seats.

### Measurements [Canonical: standard measures for change-point detection]
- **Detection delay** $D = t_{\text{trigger}} - t_{\text{switch}}$ for the first trigger within 150 hands after a switch. Report the median and IQR.
- **False-alarm rate:** triggers more than 150 hands from any switch, per 1,000 hands.
- **Missed detection:** a switch with no trigger within 150 hands.
- **Cost:** bb/100 in the 100 hands after each switch, A6 vs. A7, paired by seed.

The README found change detection **costs** chips after one switch, because halving λ also stops `final` exploiting the new style. This experiment tests whether that holds across many switches, and whether a softer response (for example, setting λ to $0.75\lambda$ instead of halving it) fixes it.

---

## 8. Mirror (`mirror.py`): copies `final`'s recent behavior

**What it tests:** feedback loops in `final`'s opponent model. If `final` adapts to a bot that copies `final`, does the result settle or swing back and forth?

### Design [Heuristic]
Over a sliding window of the last $W=50$ hands, the mirror measures `final`'s:
- preflop raise rate $r_{pf}$;
- postflop bet rate $r_{b}$;
- median bid-to-pot ratio $\tilde\beta$;
- fold-to-bet rate $f$.

It then plays a `RuleBot` with those numbers:
- `open_frac` $= r_{pf}$, clipped to $[0.05, 0.9]$;
- bets postflop with the top $r_b$ share of its made-hand categories;
- bids $\tilde\beta P$;
- calls with the top $1-f$ share of hands.

**What to measure.** The **autocorrelation over time** of the bid-to-pot ratios of both bots. A significantly negative lag-$k$ autocorrelation, or a spectral peak, means the two models are chasing each other in a cycle. **[Canonical: time-series diagnostics]** Report whether `final`'s λ also swings with the cycle.

---

## 9. EXP3 meta-bot (`exp3_meta.py`): learns which style beats `final`

**What it tests:** robustness against an opponent that is **guaranteed** to approach the best of its strategies in the long run. It's also a stepping stone toward the ML agents.

### Intuition
The bot has $K$ expert strategies. Each block of hands it picks one, sees how many chips it won, and shifts weight toward experts that have done well. It explores the others a little, so it keeps checking whether they have improved.

### Math [Canonical: EXP3, Auer, Cesa-Bianchi, Freund & Schapire 2002]

**The experts** ($K=5$): `made_hand`, `maniac`, `sniper`, `pusher`, `counter_cbet`. Each runs every hand inside the meta-bot, so its learner keeps getting data even when it isn't the one choosing actions. The learners see all public information; only the chosen expert's actions are played.

**Blocks.** Pick an expert once per block of $L$ hands, so $T = 1000/L$ choices per match.

**Reward.** The block's chips $C$ for the chosen expert, scaled to $[0,1]$:
$$r = \operatorname{clip}\!\left(\frac{C/L + M}{2M},\ 0,\ 1\right)$$
with $M = 20$ chips per hand. Clipping adds bias, but it's needed to keep the reward bounded. **[Heuristic]**

**Update:** for $\gamma\in(0,1]$,
$$p_k = (1-\gamma)\frac{w_k}{\sum_j w_j}+\frac{\gamma}{K},\qquad \hat r_k=\frac{r}{p_k}\mathbf 1\{k=k_t\},\qquad w_k\leftarrow w_k\exp\!\Big(\frac{\gamma\,\hat r_k}{K}\Big)$$

Dividing by $p_k$ makes the estimate of each expert's reward unbiased, even though only one expert is played per block.

**Regret bound:** **[Canonical, Auer et al. 2002, Cor. 3.2]**
$$\mathbb E[G_{\max}] - \mathbb E[G_{\text{EXP3}}] \le 2\sqrt{e-1}\,\sqrt{gK\ln K},\quad \text{with } \gamma=\min\!\Big\{1,\sqrt{\tfrac{K\ln K}{(e-1)g}}\Big\},\ g \ge G_{\max}$$

where $G$ counts reward summed over blocks.

**[Derived] Check how much one match can teach it.** With $L=25$, a match has $T=40$ blocks; take $g = T = 40$ and $K=5$. The bound is
$$2\sqrt{e-1}\sqrt{40\cdot5\ln5}\approx 2(1.31)(17.9)\approx 47 \text{ reward units},$$

which is **more than the 40 units available**. Over a single 1,000-hand match the guarantee says nothing. So:
1. **Within one match,** EXP3 works as a randomized expert mixture that adapts a little, not a converged learner. Report its weight trajectories honestly.
2. **Across matches:** add the option `persist=True` to carry $w$ across a series of matches against the same `final`. For $n$ matches, $g = 40n$, and the regret **per block** shrinks like $O(1/\sqrt{n})$. Run a 25-match series and plot the bb/100 of each match. If EXP3 learns, the curve trends against `final`.

This is the same problem `final` faces (strategy doc §13): poker rewards are noisy, so 1,000 hands is a short time to learn anything. Measuring it from the adversary's side is a result worth reporting in its own right.

### Interface
```python
class Exp3Meta(AdaptiveBot):
    def __init__(self, experts: Sequence[str], block: int = 25, M: float = 20, gamma: float | None = None,
                 persist: bool = False): ...
```

---

## 10. Sanity tests (`tests/test_adaptive.py`)

Each adversary must **show that it works against a simpler target** before its result against `final` means anything.

| Bot | Test | Pass condition |
|---|---|---|
| RLS learner | Synthetic linear data with noise, then a parameter shift at $t=500$ | $\lVert\hat\theta-\theta\rVert<0.1$ by $t=400$; recovers within 150 hands after the shift |
| EXP3 learner | 3-armed Bernoulli bandit, means (0.4, 0.5, 0.7), 2,000 rounds | Best arm's $p_k > 0.6$ at the end; mean over 50 seeds |
| Sniper | vs. `bid0.5pot` (bid fully predictable from the pot) | RLS $R^2 > 0.95$; beats `made_hand` (same betting) by a significant margin vs. `bid0.5pot` |
| Pusher | vs. A0 (no cap) | A0's average price / $b^*$ rises significantly vs. A0 against `made_hand` (paired by seed) |
| Counter-c-bet | vs. `nit` (folds anything but strong hands) | Positive bb/100, and raise frequency rises over the match |
| Switcher | Trace | Switch times are identical in both seats of a duplicate match; style pool uniform (χ² test) |
| Mirror | vs. `maniac` | Converges to raise rate > 0.8 within 100 hands |
| Exp3Meta | vs. `check_call` | Weight concentrates on the value-betting expert (`made_hand` or `maniac`) |
| All | 20 matches vs. `random` with the clock on | 0 illegal actions, 0 timeouts, < 15 s clock per match |
| All | Architecture | No imports of `apbot.engine`, `apbot.strategy`, or `opponents.model` |

---

## 11. Registry and how the results are reported

```python
ADVERSARIAL = ("sniper", "pusher", "counter_cbet", "switch_bet", "switch_bid", "switch_all",
               "mirror", "exp3_meta")
```

**Rule: ADVERSARIAL is never used for tuning.** If a weakness found here leads to a fix in `final`:
1. Record the before and after on ADVERSARIAL.
2. Re-run TRAIN and HELDOUT, to show the fix didn't cost anything elsewhere.
3. Re-run GTO Wizard on the official engine, to confirm the headline still holds.
4. Add a **fresh variant** of the adversary that found the weakness (new seed, new parameters) to ADVERSARIAL, and report on it too. The fixed bot must be judged on opponents it wasn't fixed against. This is the same protocol as moving `made_hand` into HELDOUT.

**Statistics.** Same as the existing setup: duplicate deals, confidence intervals computed over matches (hands within a match are dependent because both bots adapt), bb/100 with 95% CI. **[Canonical: CLT over independent matches]**

The adaptive opponents also make `final`'s results within a match **non-stationary**. So report bb/100 both for the whole match and for **hands 501–1000**, since that half is where adaptation should show.

---

## 12. Optional: iterated best response (`experiments/ibr.py`)

**[Canonical idea: iterated best response; fictitious play (Brown 1951) is the averaged version.]**

```
challenger_0 = final
for k = 1..K:
    challenger_k = tune(StrategyParams, objective = bb/100 vs final_{k-1})    # experiments/tune.py
    final_k      = tune(StrategyParams, objective = bb/100 vs {TRAIN ∪ challenger_1..k})
log θ_k (μ, κ_a, η, ρ_0, λ_max, ...) for both bots
```

**What it shows:**
- Whether the parameters **converge**, as they would near an equilibrium of the parameterized game, or **cycle**, as in rock-paper-scissors.
- How much worse `final_k` becomes against an opponent tuned specifically to beat it. This is a rough lower bound on **exploitability** within the parameter space.

Keep $K \le 5$, because each tuning step is a full grid search. A cycle in μ would be an interesting finding for the write-up.

---

## 13. Outputs (`results/adversarial.md` + figures)

| Output | Content |
|---|---|
| Win table | `final` vs. each ADVERSARIAL bot: bb/100 [CI], hands 1–1000 and 501–1000, matches won |
| Ablation vs. adaptive bots | The A0–A8 ladder re-run against ADVERSARIAL, with step gains paired by seed. Shows **which components hold up** when opponents adapt. |
| Bid predictability | Sniper's out-of-sample $R^2$ on `final`'s bid; sniper's bb/100 vs. $R^2$ across `final` variants (with and without noise and binning) |
| Push dynamics | `final`'s price / $b^*$ and the anti-push flag $\rho$ over hands vs. `pusher`, with the cap on and off |
| Defense against raises | `final`'s fold-to-raise after winning the card, over hands, vs. `counter_cbet`; bb/100 in the "won card, faced raise" situation |
| Change detection | Detection delay (median, IQR), false-alarm rate, missed detections; A6 vs. A7 cost after a switch, for each switcher variant |
| Feedback | Autocorrelation plot of both bots' bid/pot ratios vs. `mirror` |
| EXP3 | Weight trajectories (one match); bb/100 per match across a 25-match `persist=True` series |
| IBR (optional) | μ and λ_max over iterations for both bots |

The README gets one new section, **"Against opponents that adapt,"** with the win table and one figure. That replaces the current limitation "Against an opponent that adapts, the edge would be smaller" with a measurement.

---

## 14. Implementation order

| Step | Work | Size |
|---|---|---|
| 1 | `base.py`, `features.py`, `learners.py` (RLS, Beta, EXP3) + learner tests | 1 day |
| 2 | `sniper.py` + `pusher.py` (they share the bid model) + sanity tests | 1–2 days |
| 3 | `counter_cbet.py` + tests; first diagnosis of the −113 leak | 1 day |
| 4 | `switcher.py` (3 variants) + change-detection measurements | 1 day |
| 5 | `mirror.py`, `exp3_meta.py` (+ series mode) | 1–2 days |
| 6 | `experiments/adversarial.py`, registry `ADVERSARIAL`, README section | 1 day |
| 7 | *(Optional)* `experiments/ibr.py` | 1–2 days |
| 8 | *(Optional)* Official-engine runs for the 2–3 most informative adversaries, via `bots/` entry points, mirroring `mit_player.py` | 0.5 day |

Steps 2 and 3 matter most: they target the two places `final` is most likely to be exploitable, the predictability of its bids and its defense against raises after it bets.

---

## 15. Risks and open questions

- **The adversaries could be too weak.** If `final` beats every adaptive bot by thousands of bb/100, as it beats the rule-based ones, the suite shows little. **Mitigation:** the sanity tests require each adversary to beat a simpler target, and the IBR challenger (§12) is, by construction, tuned to beat `final`.
- **Overfitting to the adversaries.** The four-step protocol in §11 guards against it. Don't skip step 4.
- **Learners running out of clock.** The sniper and pusher run a 64-point EV grid each auction. Use the log-normal CDF in closed form (vectorized); don't integrate with Monte Carlo. Budget: under 2 ms per auction.
- **Noisy results.** Adaptive bots raise the variance between matches. Use pilot runs to size each experiment: $n \gtrsim (1.96\,\hat\sigma_{\text{match}}/\mu)^2$ matches.
- **Legacy bots** (older MIT bots with a bid-policy shim) are left out of this design. Add them later only if a style is missing that this suite doesn't cover.

## References
- Auer, P., Cesa-Bianchi, N., Freund, Y. & Schapire, R. (2002). The Nonstochastic Multiarmed Bandit Problem. *SIAM J. Computing*. (EXP3)
- Freund, Y. & Schapire, R. (1997). A Decision-Theoretic Generalization of On-Line Learning. *JCSS*. (Hedge)
- Brown, G. W. (1951). Iterative Solution of Games by Fictitious Play.
- Haykin, S. *Adaptive Filter Theory*. (recursive least squares with a forgetting factor)
- Ganzfried, S. & Sandholm, T. (2015). Safe Opponent Exploitation. *ACM TEAC*.
- The repo's own docs: `docs/auction-pokerbot-strategy-tdd.md`, `docs/gtowizard-diagnostics.md`, `RULES.md`.

---

## Appendix A. Implementation notes and deviations (2026-12-10)

Everything in §3–§12 is implemented, and step 8 needs no new code (`scripts/build_mit_bot.sh <name>` already serves any registry name through `bots/mit_player.py`). The fast tests (`APBOT_STRICT=1 uv run pytest -m "not slow"`) cover the learners, the closed forms and each bot's mechanics. The §10 sanity tests that play many full matches are marked `slow`. The places where the code departs from the text above, and why:

| § | Doc says | Implemented | Why |
|---|---|---|---|
| 3 | Files `base`, `features`, `learners` + one per bot | Also `styles.py`: name → playing style for the meta-bots. `nit()` and `zero_bid()` moved from `registry.py` to `opponents/baselines.py` (registry re-exports them) | The registry imports `apbot.strategy`, which the adversaries must not import. The architecture test now also forbids `apbot.registry` and `apbot.tournament` in `opponents/adaptive/` |
| 3 | `AdaptiveBot.act` decides | `act` = `see` (tracker + features) → `decide` → legality repair → `commit` (record the action sent) | Meta-bots (switcher, EXP3) run every expert's `see`/`commit` on every hand and call only the playing expert's `decide`, so each expert learns from hands another expert played (§9: "learners see all public information"). Learning uses the action actually sent, never the expert's own intent |
| 4 | 64-point grid on [0, stack] | 64 points evenly spaced in log(1 + b), rounded to integers | An evenly spaced grid has 6-chip steps, coarser than most bids in limped pots. In log space every bid up to about 9 chips is on the grid, and above that the step is about 10%, the resolution of the bid model (σ is in log units) |
| 4 | Implied odds "the same way `final` does" | A chip bonus B = (μ−1)·Δ·P for winning the card, in place of `final`'s equity transform | Both give the same break-even bid μ·b*: e_W(P+b) − b + (μ−1)PΔ = e_L(P+b) ⇒ b = μPΔ/(1−Δ) (tested). `final`'s transform e_W′ = e_L + μΔ/(1−Δ+μΔ) exceeds 1 on **5.1%** of random (hand, flop) spots at μ = 1.8 and **46.7% at μ = 4.2**, `final`'s tuned value (3,000 random spots, 2,000 CRN rollouts each). When e_W′ > 1 the winner's payoff e_W′(P+x) − x *rises* with the price x. Against `final`'s empirical F that is capped at one chip over the highest bid seen; against the sniper's continuous log-normal F it sent the best response to the whole stack. With the bonus, each extra chip of price still costs 1 − e_W. **Finding about `final`:** on about half of all flops it values the card as worth any price. The push experiment (§5) measures what that costs; per §11, any fix to `final` goes through the four-step protocol |
| 4 | Residual variance σ̂² as an EWMA of squared errors | An exponentially weighted mean (same λ_f) of a-priori errors, started after 2 × dim observations from a weak prior σ₀ = 1, floored at 0.05 | The first errors come from a θ still being identified from fewer points than parameters, and say nothing about the bidder's noise |
| 4 | RLS as written | Same recursion, plus a covariance windup guard: eigenvalues of S clipped at their initial value 10³ | With forgetting, S grows like λ_f^−t in directions the features never excite. Examples: a flag that stays 0, or the won-share when `final` wins every auction (then collinear with the intercept). The first observation that excites such a direction would get a huge gain. Rescaling S to a fixed trace was rejected because it also stops forgetting in the excited directions |
| 4 | "Report R²" | Two prequential (out-of-sample) scores after the 30-hand warm-up: `r2` against the variance of the scored bids, and `r2_vs_marginal` against an exponentially weighted running mean | The law-of-total-variance argument is about the first. The second answers "does conditioning on φ beat ignoring it?" directly |
| 4 | Texture features | `connected` = the flop's distinct ranks fit in 5 consecutive ranks (ace high or low); `high_card` = top rank / 12; ties count 1/2 in the won share | Binary, exact definitions that can be checked; a tie gives both players a card |
| 5 | τ = 0.08 | τ = 0.35 | Δ against a random hand on a random flop has median 0.353, 5th percentile 0.183, and only 0.7% of spots below 0.08 (same sample as above). With τ = 0.08 the pusher would push on fewer than 1% of auctions. 0.35 makes it push on about half (measured: 97 pushes in 205 post-warm-up auctions in a 400-hand pilot against `final`). Δ counts both sides of the auction (we gain a card *and* they don't), so it is much larger than the one-sided gain |
| 6 | Bet B into pot P, raise to R | General form: risk r = R − (own chips already in this street); EV relative to folding φ·P_now + (1−φ)(ê·P_final − r); threshold r/(P_now + r). B = the opponent's raise-to total; size buckets bet/pot-before-bet ≤ 0.5, ≤ 1.1, above | Reduces to the doc's R/(P+B+R) when we had nothing in (tested). The general form also covers their raise over our bet |
| 7 | Pool of 8 styles | `switch_bet` pool: check_call, nit, maniac, made_hand (bid 20). `switch_bid`: fixed5, fixed100, bid_everything (made_hand betting). `switch_all`: all 8. h = 1/100 as `switch_*`, h = 1/250 registered as `switch_*_h250` | fixed5 / fixed100 / bid_everything bet exactly like check_call, so with the bid pinned at 20 a switch between them changes nothing |
| 7 | "Seeded, so duplicate matches see identical switch times" | An optional `Bot.set_match_stream(rng)` hook, called by the local runner with a stream seeded by (match seed, A/B role) (`core/rng.match_stream`). The whole schedule is drawn up front from it | Each bot's own rng differs between the two halves of a duplicate match, so nothing else could give identical switch times. The official engine never calls the hook, and the switcher then uses its own rng. The stream reveals no more than the bot's existing rng: both derive from the match seed |
| 7 | Cost: A6 vs. A7, "a softer response (0.75λ)" | New `StrategyParams.change_penalty` (default 0.5, so `final` is unchanged); `A7-soft` uses 0.75 | The factor was hard-coded in `OpponentModel._detect_changes` |
| 8 | "Calls with the top 1 − f share" | Postflop: a hand is placed at the randomized percentile P(cat < c) + U·P(cat = c) of the category distribution for that street and hole count (Monte Carlo, 20,000 deals, fixed seed). It bets or raises if that percentile ≥ 1 − r_b and calls if ≥ f. Preflop: call_frac = max(open_frac, 1 − f) | Categories are discrete, so no cutoff alone hits a share. The randomized transform is exactly uniform, so the shares are exact (tested). The doc gives no preflop calling rule |
| 9 | `Exp3Meta(experts, block, M, gamma, persist)` | Also `n_matches`, the planned series length, used only for the default γ (g = 40·n) | Cor. 3.2's γ needs a bound on G_max, which depends on the series length |
| 10 | RLS recovers to ‖θ̂−θ‖ < 0.1 within 150 hands of a shift | Tested with a shift of norm 0.3, plus a separate test that the error decays as λ_f^n·‖shift‖ (n = 50, 150, 300) for a shift of norm 3 | With λ_f = 0.99 the old regime still holds 0.99^150 = 22% of the weight 150 hands later, and the estimation noise floor is about 0.02–0.03. So the 0.1 threshold is reachable only for shifts up to about 0.3; the decay law is the real check |
| 10 | Sniper: beats `made_hand` (same betting) vs. `bid0.5pot` | Beats its own no-prediction version (cold-start μ·b* for the whole match, `warmup` = ∞), paired by seed, 95% lower bound > 0 (2026-12-11) | `made_hand` also bids differently: at 0.7–1.3 pot it outbids a 0.5-pot bidder every time, and the auction is second-price (RULES.md), so it already buys every card at the lowest possible price. A sniper can only gain by declining cards. Measured over 8 seeds: sniper − `made_hand` −149 ± 47 (μ = 1.8 declines 8% of cards worth buying), +16 ± 13 at μ = 4.2, +10 ± 8 at μ = 7.5; sniper − no-prediction sniper +129 ± 36 |
| 10 | Counter-c-bet vs. `nit`: positive bb/100 and rising raise frequency | Both halves vs. a new baseline `cbet_fold` (bets 1× pot when checked to, folds to a raise without two pair+). The bb/100 half is counter_cbet minus its own no-raise version (same bids, `made_hand` betting), paired by seed, 95% lower bound > 0 (revised 2026-12-11) | `nit` bets only "strength 2" hands, and RuleBot re-raises those, so `nit` never folds once it has bet. Measured over 16 seeds: raising costs −71 ± 16 bb/100 against `nit` (74 value raises and 27 exploration raises per match, 0 bluffs), and earns +259 ± 64 against `cbet_fold`. The first version kept "positive bb/100 vs. `nit`" and failed (−131) |
| 10 | Pusher: A0's average price / b* | Mean over A0's won auctions of (price paid) / (its b*), per match, paired by seed vs. the pusher with pushing off (bids 0 where it would push), one-sided paired t-test (revised 2026-12-11) | A0 bids exactly b* (μ = 1, no noise), so its price never exceeds b*; the ratio measures how close to its own valuation it is made to pay. Against `made_hand` (the first version, which failed) A0 wins about 7 of 628 auctions, only where the opponent bid just under A0, so the ratio measures that selection, not pushing. Measured: 0.36 vs. 0.005, p ≈ 10⁻⁹ |
| 10 | Exp3Meta vs. `check_call`: weight concentrates on `made_hand` or `maniac` | The criterion as written is kept as a strict expected failure; a second test checks the learning loop with M = 60 over a 20-match series that keeps its weights (2026-12-11) | With the deployed M = 20 chips per hand, 48–81% of blocks clip at reward 1 against `check_call`, so the four `made_hand`-betting experts and `maniac` average 0.92–0.94 alike, although `maniac` wins twice as much (+2680 vs. +1331 bb/100). Unclipped (M = 400) the rewards differ by 0.03 per block, far below EXP3's regret bound over 40 blocks. With M = 60 and 20 matches the share reaches 0.686 (`maniac` alone 0.555). The deployed bot is unchanged, because the adversarial results were measured against it; against `final` half its blocks clip (32.5% at 0, 17.5% at 1) |
| 10 | Switcher: style pool uniform (χ²) | χ² on the style that starts each regime, plus the switch rate per hand boundary = h | The mean length of regimes that fit inside a 1,000-hand window is biased low (long regimes are cut off at the edges), so the rate is the unbiased check of the hazard |
| 12 | `tune(StrategyParams, …)` | Grid μ ∈ {1.8, 4.2, 7.5, 14} × λ_max ∈ {0.4, 0.8}, all else at `final`'s tuned values; rows at ladder step A7, as `experiments/tune.py` | Fixed rollout counts make each configuration's result independent of machine load; μ and λ_max are the two parameters §13's IBR figure tracks |
