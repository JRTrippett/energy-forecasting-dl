# OPIM 5509 final model (DeepLearningJon): GRU ensemble trained on HRRR forecasts

Live from Nov 29, 2026, 1:25 PM ET (`model_version` 2026-11-29T18:25:41Z) through the scoring week.
`range_method: "lstm_quantiles_pooled"` (3 HRRR runs), `range_widen` 1.2. Keras 3.15.1, the same version as
`forecast-24h-dl`.

## The network (unchanged contract with `forecast-24h-dl`)
Two inputs from `make_inputs`: past (168 h x 3: scaled load, hour sin/cos) and future (24 h x 13: 5 weather + 8 calendar).
Conv1D(32, 3) -> MaxPooling1D(2) -> GRU(64) encoder -> RepeatVector(24) + future -> GRU(64, return_sequences)
-> TimeDistributed(Dense(20)) = 20 percentiles per hour, pinball loss. Three seeds averaged inside one `model.keras`
(Average layer), 143,676 parameters.

## How it got here
1. **Nov 24, Part 2** (`OPIM5509_FP2_ColdSeason_GRU_Ensemble.ipynb`, then `OPIM5509_FP2_Quick_Ship.ipynb`): tuning
   round ranked on the cold season (Oct 15 2025 to Jan 15 2026), cold-season sample weights (3x mid-Oct to mid-Jan,
   1.5x shoulder months), 3-seed ensemble, width calibrated on real HRRR forecasts, refit on all data. Trained on
   **observed** weather.
2. **Nov 29**: live check (Nov 24-29, Thanksgiving Thu/Fri excluded): 88% inside at widen 1.4, so widen 1.2.
3. **Nov 29, final model** (`scripts/`): the same network trained on **HRRR forecasts as issued** (the 3 newest runs
   usable at each issue hour) instead of observed weather, so it learns how wrong forecasts are. Head to head, same
   seeds, same early stopping, tested the way production runs (3 HRRR runs pooled):

| Nov 15 - Dec 31, 2025 (3-network ensembles) | CRPS (MW) | CRPS skill | Inside (widen 1.2-1.3) | Bias (MW) |
|---|---|---|---|---|
| Trained on observed weather | 60.9 | 0.729 | 81% | +30 |
| **Trained on HRRR forecasts** | **53.6** | **0.761** | **82.5%** | **+7** |

On this November with the real NWS forecasts (Nov 10-28): CRPS 55.5 vs 58.9 for the live observed-weather ensemble,
better in every hours-ahead block. The final networks were refit on all data through Oct 15, 2026, for
1.1 x the early-stopping epochs (13, 6, 11).

## Scripts (`scripts/`, run from a folder holding `data5509/` and `data5512/`)
| Script | What it does |
|---|---|
| `pull_5509.py` | download the bucket's model, card, run summary and datasets (read-only) |
| `diag_5509.py`, `widen_5509.py` | live forecasts vs actual load; width sweep on the live ranges |
| `dl5509.py` | shared code: calendar features, scaling from the live card, network, ensemble, CRPS |
| `exp_hrrr_5509.py`, `exp2_hrrr_5509.py` | observed vs HRRR training, one seed then 3-network ensembles |
| `final_hrrr_5509.py` | final 3 networks on all data, saved as one ensemble |
| `recent_5509.py` | this-November check on real NWS forecasts |
| `dryrun_5509.py` | runs the fork's `forecast-24h-dl` against the real bucket in dry-run mode with the new model |
| `ship_5509.py` | uploads model + card (old ones kept in history/) and runs the function once |

`model_final_hrrr_ensemble.keras` and `model_card.json` here are exact copies of what is live.
