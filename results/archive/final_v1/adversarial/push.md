## Push dynamics

b* here is final's own break-even bid including its implied-odds multiplier (mu b*, the quantity its anti-push cap compares with). Price = the opponent's bid when final wins the card. rho = share of final's last 50 won auctions priced above b*; the cap (bid <= b*) triggers when rho > 0.3. `final-nocap` sets rho_0 = 1, so the cap never triggers. made_hand is the non-adaptive reference.

| final       | opponent   | price_over_bstar   |   share_priced_above_bstar |   share_capped |   final_won_card |   pusher_push_share | final_bb100       |
|:------------|:-----------|:-------------------|---------------------------:|---------------:|-----------------:|--------------------:|:------------------|
| final       | pusher     | 0.88 [0.85, 0.90]  |                      0.268 |          0.354 |            0.755 |               0.464 | +227 [+135, +319] |
| final       | made_hand  | 0.66 [0.52, 0.79]  |                      0.056 |          0     |            0.943 |                     | +324 [+231, +417] |
| final-nocap | pusher     | 1.15 [0.95, 1.36]  |                      0.376 |          0     |            0.805 |               0.464 | +215 [+136, +295] |
| final-nocap | made_hand  | 0.66 [0.52, 0.79]  |                      0.056 |          0     |            0.943 |                     | +314 [+231, +397] |

