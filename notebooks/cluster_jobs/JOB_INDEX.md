# Job index

Every cluster job, in order. **In repo** shows whether the code is copied into this folder (and where). Weeks are approximate. Jobs marked *to confirm* are reconstructed from notes and will be checked against the cluster folders.

## Phases 1–2: replication and overfitting study (Weeks 17–19)

| Job | Week | What it did | Result | In repo |
|---|---|---|---|---|
| 1 | 17 | Replication battery, part 1: 8 frameworks (same-day, plus Pure NN and HestonFeature one day ahead), reduced settings | First cluster results; fed the Week 17 comparison | 01 (to add) |
| 2 | 17 | Replication battery, part 2: BS+NN and Heston+NN, one and five days ahead | Completed the 18-framework grid with the five-day batch | 01 (to add) |
| *to confirm* | 17 | Five-day batch: Pure NN and HestonFeature sequential, five days ahead | | 01 (to add) |
| *to confirm* (about 3–12) | 18–19 | All 18 frameworks rerun at the paper's settings (800 epochs, batch 32); (16, 8) network; dropout 0.1 / 0.2 / 0.3; (128, 64, 32, 16) network at dropout 0 / 0.02 / 0.4 | Section 4 of the overview; the 2.397 HestonFeature control | 02 (to add) |

## Phase 3: calibration diagnostics (Weeks 19–20)

| Job | Week | What it did | Result | In repo |
|---|---|---|---|---|
| 13 *to confirm* | 19 | Warm-start vs 10-restart multistart calibration, 50 days, calls and puts | Puts often stuck in local minima (multistart better on 46 of 50 days); calls fine | 03 (to add) |
| 14 | 20 | Multistart with all 10 solutions saved; grouped solutions into distinct valleys | Many days with several valleys (threshold near optimizer noise) | 03 (to add) |
| 15 | 20 | Scanned the fit along the line between two valleys to test for a ridge | Ridges on many days; treated as suggestive | 03 (to add) |

## Phase 4: surface autoencoder (Week 20)

| Job | Week | What it did | Result | In repo |
|---|---|---|---|---|
| 16 | 20 | Synthetic dataset: about 1,000 LHS Heston parameter sets, option prices on a fixed 391-point grid | About 4M price vectors | 04 (to add) |
| 17 | 20 | Call-surface autoencoder (391 to 256 to 6 to 256 to 391) | Trained | 04 (to add) |
| 18 | 20 | Put-surface autoencoder | Trained | 04 (to add) |
| 19 | 20 | Encoded every real trading day's surface into 6 features per option type | 86% of days needed a few grid points filled; 0.16% skipped | 04 (to add) |
| 20 | 20 | Forecasting test: AEOnly and HestonPlusAE vs HestonFeature, five days ahead | OOS 2.30 vs 2.40; gap mostly from March 2020 | 04 (to add) |

## Phase 5: learning Heston parameters from price history (Weeks 21–22)

First a dense network (Jobs 21–42), then a CNN (Jobs 43–60). Labels are the five Heston parameters; quality is "variance explained" (see overview Section 7).

| Job | Week | What it did | Result | In repo |
|---|---|---|---|---|
| 21 | 21 | Dataset: LHS parameter sets, one 2,000-day path each, plus a 400-day prefix | First time-series dataset (later found to have a rounding-to-zero problem) | no |
| 22 | 21 | Dense parameter network (input to 256 to 6 to 256 to 5), raw prices starting at 100 | Superseded by Jobs 23–24 | no |
| 23 | 21 | Same network, prices scaled to start at 1 ("init-1"), 400- and 2,000-day windows | Mean variance explained 17–19% | no |
| 24 | 21 | Same network on raw prices starting at 100 ("init-100"), 400- and 2,000-day windows | 3–4%, near the floor: input scaling matters | no |
| 25 | 21 | Encoded real S&P 100 history with the Jobs 23–24 networks | Features for Job 26 | no |
| 26 | 21 | Forecasting test: HestonFeature plus those time-series features | Not analyzed in the notebooks | no |
| 27 | 21 | Sliced 1,500- and 1,000-day windows from the 2,000-day set | Datasets | no |
| 28 | 21 | Log returns as input instead of price levels | Best dense input: mean 26–31%, v0 up to 80% | no |
| 29 | 21 | LSTM on log returns | Not analyzed in the notebooks | no |
| 30 | 21 | **Canonical dataset**: about 3M LHS parameter sets, one 1,008-day path each, with 756/504/252-day prefixes; fixed the rounding problem | Used by every later CNN job | 05 |
| 31–32 | 21 | Deeper dense network (init-100 / init-1) | No help | no |
| 33–34 | 21 | Add squared returns as a channel | Up to 36% mean (init-1, 504 days); notebook 10, Cells 21.6–21.8 | no |
| 35–36 | 21 | Deeper network with squared returns | No help | no |
| 37–38 | 21 | Squared returns divided by dt (annualized daily variance) | Real, consistent gain (theta, v0) | 05 (Job 38) |
| 39–42 | 21 | Deeper and very deep versions of 37–38 | No help | no |
| 43–44 | 21 | **First 1D CNN**: 2 channels, kernel 3, dilated convolutions | Best rho so far (about 24% vs 17%) | 05 (Job 44) |
| 45–46 | 21 | CNN v2: more layers, average plus max pooling | Worse | no |
| 47 | 22 | CNN on 1,008-day windows | Window length is the strongest lever | no |
| 48–49 | 22 | Kernel 9 and 15 on 252/504-day windows | Smaller, consistent gains | no |
| 50 | 22 | **Kernel sweep on 1,008-day windows** | **Winner: kernel 15, mean variance explained 57.7%** | 05 |
| 51 | 22 | Realized-variance channels (5-day, 60-day, change in gap), trimmed window | 56.6%; second candidate | 05 |
| 52 | 22 | 2-channel CNN on the same trimmed window (isolates the trim's cost) | Trim costs about as much as the RV channels gain | no |
| 53 | 22 | RV channels without trimming | About the same as Job 51 | no |
| 54 | 23 | Encoded real S&P 100 history with Job 50's CNN: `cnn_z0` to `cnn_z5` per day | Feature file for the ablations | 05 |
| 55 | 23 | Same with Job 51's CNN: `cnn_rv_z0` to `cnn_rv_z5` | Feature file for the ablations | 05 |
| 59 | 24 | Kernel 21 (receptive field covers the full window) | Not analyzed in the notebooks | no |
| 60 | 24 | Kernel 21 with RV channels | Not analyzed in the notebooks | no |

## Phase 6: do the CNN features help forecasting? (Weeks 23–24)

| Job | Week | What it did | Result | In repo |
|---|---|---|---|---|
| 56 | 23 | Control vs + CNN vs + CNN with RV, five days ahead, 800 epochs | OOS 2.397 / 2.546 / 2.648: features overfit | 06 |
| 57 | 23 | Placebo: 6 random day-constant columns | OOS 4.11 | 06 |
| 58 | 24 | Epochs by dropout sweep, control and placebo | 100–200 epochs beat 800 | 06 |
| 61 | 24 | Same at 50 epochs | 50 epochs at least as good | no |
| 62 | 24 | Smaller networks: (64,32,16), (32,16), (16,8) | Smaller nets tolerate the placebo worse | no |
| 63 | 24 | CNN arms at the tuned settings | One apparent gain: (128,64,32,16), p = 0.1, about 0.12 to 0.15 | 06 |
| 64 | 24 | Seed replication (6 seeds) | The gain did not replicate; seed spread about 0.30 | 06 |
| 65 | 24 | Wider (256,128,64,32) network, dropout grid | Control 2.11 at p = 0.02; larger placebo penalty | no |

## Phase 7: zero-weight add-on test (Week 25)

| Job | Week | What it did | Result | In repo |
|---|---|---|---|---|
| 66 | 25 | Control rerun saving each day's weights; placebo/CNN arms start from them with new weights at zero, +100 mini-batch epochs | Every arm worse, even in-sample (training noise) | 07 |
| 67 | 25 | Stable extra stage (full batch, dropout off, lr 1e-4), +250 to +2,000 steps, 2 configurations, with a control-continued arm | In-sample falls for every arm; CNN equals control-continued | 07 |
| 68 | 25 | Same, every 25 steps to +500, (128,64,32,16) and (16,8) at p = 0.02 | As Job 67 | 07 |
| 69 | 25 | Same for 5 more configurations | CNN within ±0.015 of control-continued; placebo worse, up to +0.13 at high dropout | 07 |
| 70 | 25 | Placebo and CNN rerun, also scoring OOS with day t's feature values held fixed on day t+5 | In progress | 07 |
