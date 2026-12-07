# Rules: MIT Pokerbots 2024 Auction Hold'em

Every rule below comes from the official engine, so anyone can check it:

- **Engine:** https://github.com/mitpokerbots/engine-2024 (`engine.py`, `config.py`), commit
  `3473fac` (2024-01-30). `scripts/fetch_references.sh` clones it to `external/engine-2024`.
  Line numbers below refer to that commit.
- **Plain-language summary:** the [GTO Wizard AI write-up](https://github.com/gtowizard-ai/mitpoker-2024) of the same game.

The port in `src/apbot/engine/holdem_auction.py` reproduces this method by method.
`tests/test_conformance.py` checks that by replaying random hands through both engines.

---

## 1. Match

| Item | Value | Source |
|---|---|---|
| Players | 2 (heads-up) | `engine.py` `Game.run` |
| Hands per match | 1000 | `config.py` `NUM_ROUNDS` |
| Stacks | 400 chips each, **reset every hand**; the score is the cumulative chip delta (bankroll) | `config.py` `STARTING_STACK` |
| Blinds | small 1, big 2 | `config.py` `SMALL_BLIND`, `BIG_BLIND` |
| Seats | The two bots swap seats every hand. In a hand, index 0 is the small blind | `engine.py:539` |
| Clock | 30 s of thinking time per bot for the **whole match** (≈ 30 ms per hand). A bot that runs out gets automatic actions for the rest of the match | `config.py` `STARTING_GAME_CLOCK`, `ENFORCE_GAME_CLOCK`; `engine.py` `Player.query` |
| Deck | Standard 52 cards, reshuffled every hand | `engine.py:485` `run_round` |

## 2. One hand

1. **Preflop.** Each seat gets 2 hole cards. The blinds are posted, and the small blind (seat 0) acts first.
   If the small blind just calls, the big blind can check or raise (`engine.py:151`).
2. **Flop + auction.** The 3 flop cards are dealt, and the auction runs *before* flop betting (`engine.py:136`):
   - Both players submit a sealed `BidAction(amount)` with `0 ≤ amount ≤ own stack` (`engine.py:121`).
     The big blind submits first, but neither bot sees the other's bid until both are in.
   - **Unequal bids:** the higher bidder gets a 3rd hole card and pays the **loser's bid** out of its stack,
     so the payment goes into the pot (`engine.py:178`).
   - **Equal bids:** **both** players get a 3rd hole card and **both** pay their bid (`engine.py:169`).
   - Both bids are public afterwards. Who got a card follows from the bids; the card itself is private.
3. **Flop, turn and river betting.** The big blind (seat 1) acts first on every postflop street (`engine.py:130`).
4. **Showdown.** Each player's best 5-card hand from their hole cards (2 or 3) plus the 5 board cards, scored with
   `eval7.evaluate`. Split pots are settled with integer division (`engine.py:79–91`).
   Hole cards are revealed only at showdown, never after a fold.

## 3. Betting details

| Item | Value | Source |
|---|---|---|
| Legal actions | Nothing to call: Check, plus Raise if both players have chips. Facing a bet: Fold or Call, plus Raise unless calling puts you all in or the opponent is all in | `engine.py:93` |
| Raise amounts | Raise **to** a pip total. Min = your pip + cost to call + max(cost to call, big blind), capped by what the opponent can match. Max = all in, capped the same way | `engine.py:110` |
| No limit | Any raise-to in [min, max] | `engine.py:110` |
| Fold payoff | The folder loses everything it has put in this hand | `engine.py:147` |

## 4. Illegal actions and timeouts

| Situation | What the engine does | Source |
|---|---|---|
| Illegal or out-of-range bid | Treated as `BidAction(0)` | `engine.py:380` |
| Any other illegal action | `CheckAction` if legal, otherwise `FoldAction` | `engine.py:380–382` |
| Out of game clock | Every later decision gets the same fallback, and the bot isn't asked | `engine.py` `Player.query` |

## 5. Deck positions (needed for the conformance test)

The engine deals hole cards from the top (`deck.deal(2)` twice). The board is the next 5 cards. The auction card comes from
the **bottom** of the remaining deck (`deck.peek(48)[-1]`). On a tie, seat 0 gets the bottom card and seat 1 the
one above it. With a 52-card shuffled list, that means:
`hands = deck[0:2], deck[2:4]; board = deck[4:9]; auction card = deck[51] (tie: seat 1 gets deck[50])`.

## 6. Answers to the strategy TDD's §2 checklist

| Question (docs/auction-pokerbot-strategy-tdd.md §2) | Answer | Source |
|---|---|---|
| Stack, blinds, hands per match | 400, 1/2, 1000 | `config.py` |
| Who pays what on a tie | Both get a card and both pay their (equal) bid | `engine.py:169` |
| What is revealed after the auction | Both bids: each player's `RoundState.bids` holds both amounts | `engine.py:422` |
| Time bank and penalty | 30 s per match; after it runs out every action is the fallback (check, else fold; bid 0) | `config.py`, `engine.py` `Player.query` |
| How matches are scored | **Not published.** The engine reports cumulative chips; the 2024 tournament's ranking rule is not in the engine or the GTO Wizard write-up. So the §11 lead lock is implemented but off in the submitted bot (`final`), and measured separately (row A8 vs. A8-nolock) | — |
| Acting order | Preflop: small blind (seat 0) first. Flop, turn, river: big blind (seat 1) first | `engine.py:130`, `engine.py:151` |

---

## 7. Change log
| Date | Change | Why |
|---|---|---|
| 2026-12-07 | Switched the project from YUTC Auction Poker to MIT 2024 Auction Hold'em | The YUTC rules aren't public; the MIT rules are fully specified by public code |
| 2026-12-07 | Added §6, the answers to the strategy TDD's §2 checklist | Required by the TDD before implementing the strategy |
