## Push dynamics

b* here is final's own break-even bid including its implied-odds multiplier (mu b*, the quantity its anti-push cap compares with). Price = the opponent's bid when final wins the card. rho = share of final's last 50 won auctions priced above b* (descriptive). The cap (bid <= b*) binds on a significant calibration excess (anti_push_mode = "calibrated"; docs/adversarial-evaluation.md §5.2). `final-nocap` sets anti_push_mode = "off", so the cap never binds. made_hand is the non-adaptive reference.

| final       | opponent   | price_over_bstar   |   share_priced_above_bstar |   share_capped |   final_won_card |   pusher_push_share | final_bb100       |
|:------------|:-----------|:-------------------|---------------------------:|---------------:|-----------------:|--------------------:|:------------------|
| final       | pusher     | 0.98 [0.82, 1.14]  |                      0.286 |          0.285 |            0.766 |               0.464 | +251 [+151, +351] |
| final       | made_hand  | 0.62 [0.57, 0.68]  |                      0.056 |          0     |            0.943 |                     | +333 [+249, +417] |
| final-nocap | pusher     | 1.13 [0.99, 1.27]  |                      0.377 |          0     |            0.806 |               0.464 | +216 [+143, +290] |
| final-nocap | made_hand  | 0.62 [0.57, 0.68]  |                      0.056 |          0     |            0.943 |                     | +333 [+249, +417] |

