# To The Moon 2: Pair Relative-Value Signal Research

QFGB-890T / FNGB-74DD, Fordham, Fall 2026. Team: **Heet Mehta** (CTO), **Rishi Chauhan** (COO).

## The question
BTC, ETH, SOL, XRP and DOGE perpetuals usually move together. When one drifts away from another for a short time, does that gap close? Can we forecast the gap's next move well enough to trade it after costs?

## Data
Course Binance USDT-M perpetual data, 1-minute bars (`level1_1min`, `trade_1min`), 1 Jan 2023 – 30 Nov 2025, 5 coins.
- **Development:** Jan 2023 – Jul 2025.
- **Clean holdout:** Aug – Nov 2025. No script has touched it yet.

## How to run (Windows PowerShell)
```
pip install -r requirements.txt
python step1_inventory.py        # lists what raw data exists
python step2_build_panel.py      # raw .csv.gz -> data/<COIN>_1min.pkl   (~4 min; set ROOT at the top first)
python step3_combine_panel.py    # -> work/panel.pkl
python step4_correlations.py     # plots 01-04 (correlations, high-vol day, index)
python step5_features.py         # cointegration scan (plot 05) + 15-min pair features
python step6_feature_survey.py   # feature stats, distributions, cross-correlation, VIF, IC by year (plots 06-08)
python step7_model.py            # walk-forward model, baselines, improvement loop, cost staging (~2 min)
python step8_plots.py            # plots 09-10
python step9_placebo.py          # sign-flip placebo test
python step10_m2_horizons.py     # Milestone 2: longer horizons, lead-lag and slow-gap tests (~4 min)
python step11_m2_trading.py      # Milestone 2: size of the edge, cost-aware event strategy, break-even fee
python step12_m2_plots.py        # plots 11-14 and the robustness tables
```
Plots are saved to `figs/`, and tables and intermediate files to `work/`.

## Results (development period, walk-forward out-of-sample, Jun 2023 – Jul 2025)
| | OOS IC (next 1h) | Break-even fee (bps per side per leg) | Net %/yr at 2 bps / 5 bps |
|---|---|---|---|
| Best single feature (`last_bar`) | 0.91% | – | – |
| Milestone 1: combined signal + trading layer | 1.77% | 0.94 | -17 / -66 |
| Milestone 2: event strategy (strong signal, volatile pair) | 1.77% | 2.60 | +1.6 / -6.3 |
| Milestone 2 without its best 3 days | 1.77% | 0.89 | – |

- **The signal is real.** The combined forecast roughly doubles the best single feature (t = 5.5 on non-overlapping hourly samples), and the realised move rises with signal strength.
- **It is too small for exchange fees.** The strongest 2% of forecasts are followed by a 4.4 bps move in the next hour (7.3 bps when the pair is volatile). A round trip costs about 15 bps at taker fees and 6 bps at maker fees.
- **The 2.6 bps break-even fee is fragile.** Three days produce 60% of the profit. Without them the break-even fee is 0.9 bps, so we do not claim a profitable strategy.
- **Not adopted in Milestone 2:** longer horizons (4h, 8h, 24h), lead-lag features and slower spread gaps did not improve the forecast.
- **Price-level cointegration is rare in this universe.** Only 1.5–3% of 30-day windows pass a 5% Engle-Granger test, which is below chance.

## AI use
Generative AI (Anthropic's Claude) helped write the Python pipeline, the plots and the first draft of the milestone write-up, as the course AI policy allows. The team reviewed and ran all code and checked the results.
