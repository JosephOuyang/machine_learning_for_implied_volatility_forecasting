# Project Overview: Machine Learning for Implied Volatility Forecasting

**Start here.** This page tells the story of the project from Week 14 onward in the order it happened: what question each phase asked, what we did, what we found, and where the code, figures and weekly summaries live. Each phase links to more detail; nothing below requires opening a notebook.

Supervisor: Prof. Chad Schafer. Collaborators: Joseph Ouyang, Caleb Ouyang.

**Repository layout**

| Folder | What is in it |
|---|---|
| [`notebooks/`](notebooks/) | Colab notebooks by phase (`01_` to `13_`). From Week 17 on, training ran on CMU's Wright cluster, so the notebooks mostly load results and make figures. |
| [`notebooks/cluster_jobs/`](notebooks/cluster_jobs/) | The cluster job scripts that matter, grouped by phase, with comments. [`JOB_INDEX.md`](notebooks/cluster_jobs/JOB_INDEX.md) lists all 70 jobs in one table. |
| [`figures/`](figures/) | Figures and tables produced each week. |
| [`reports/`](reports/) | The weekly summaries written at the time, one `week_NN_summary` file per week. |
| [`shared/`](shared/) | Helper code the notebooks import (`setup.py`). |
| [`sources/`](sources/) | Reference papers and source material. |

All RMSE values are in percentage points of implied volatility (IV), averaged over trading days, as in Jiang et al. (2026) Tables 4 to 6. "IS" is in-sample and "OOS" is out-of-sample.

---

## 1. Data, labels and the first replication (Weeks 14 to 15)

**Goal.** Replicate Jiang, Lazar and Marra (2026), who forecast the implied volatility of American options on the S&P 100 (OEX) with neural networks that work alongside a parametric option-pricing model.

**Data.** OEX options from OptionMetrics (via WRDS), January 2016 to August 2023: about 2.49 million option-days over 1,926 trading days, filtered as in Jiang (moneyness 0.8 to 1.6, maturity 20 to 1,094 days, no volume filter). Our IV means and standard deviations by moneyness bucket match Jiang's to within 0.003; observation counts differ slightly, most likely because OptionMetrics revises its data.

**From raw quotes to features and labels**

1. **De-Americanize.** The Heston formula prices European options, so each American option's IV is converted to a European-equivalent price (Carr and Wu, 2010).
2. **Calibrate each day.** Black-Scholes gets a single volatility per day. Heston gets five parameters (kappa, theta, xi, rho, v0), fitted separately to calls and puts by minimizing squared *price* errors (Jiang eq. 6), with prices from the Carr-Madan FFT and L-BFGS-B started from the previous day's solution.
3. **Model IVs.** Reprice every option with that day's parameters and invert Black-Scholes to get `sigma_bs` and `sigma_heston` for each option.
4. **Labels.** `label_bs_nn = sigma_market - sigma_bs`, `label_heston_nn = sigma_market - sigma_heston`, and `label_pure_nn = sigma_market`.

**Frameworks.** BS+NN and Heston+NN learn the residual between market IV and the model's IV from (moneyness, maturity); Pure NN predicts market IV directly. Each is trained either *independently* (fresh network each day) or *sequentially* (the network carries over from day to day), and evaluated same-day, one day ahead and five days ahead. The network is Jiang's 32 to 16 to 8 MLP (769 parameters).

This first replication ran locally with reduced settings (200 epochs, batch 64) to make it fast enough.

Code: [`notebooks/06_optionmetrics_sp100.ipynb`](notebooks/06_optionmetrics_sp100.ipynb). Summaries: [`reports/week_14_summary.txt`](reports/week_14_summary.txt), [`week_15_summary.txt`](reports/week_15_summary.txt).

## 2. Heston IV as a feature, not a baseline (Week 16)

**Question (Prof. Schafer).** Instead of asking the network to fit the residual left after Heston, what if Heston's IV is simply one of its inputs?

```
Heston+NN:      prediction = sigma_heston + NN(moneyness, tau)      residual on top of Heston
HestonFeature:  prediction = NN(moneyness, tau, sigma_heston)        Heston IV as an input
```

The feature framing lets the network learn any nonlinear way of combining Heston's IV with moneyness and maturity, rather than a fixed additive correction.

**Finding.** At the same-day horizon, HestonFeature lowered both IS and OOS error well below every other framework, and below Jiang's reported sequential results. This result is what prompted the full replication in the next phase.

Code: [`notebooks/07_heston_feature_extension.ipynb`](notebooks/07_heston_feature_extension.ipynb). Summary: [`reports/week_16_summary.txt`](reports/week_16_summary.txt).

## 3. The full replication battery on the cluster (Weeks 17 to 18)

After the Week 16 result we moved to the Wright cluster and reran all 18 framework-horizon combinations (6 frameworks by 3 horizons): first in Week 17 at the reduced settings (200 epochs, batch 64; Cell 17.1), then in Week 18 at the paper's settings (800 epochs, batch 32). The table below uses the paper's settings.

| Framework | Same-day IS / OOS | 1-day IS / OOS | 5-day IS / OOS |
|---|---|---|---|
| BS+NN Seq | 1.628 / 1.768 | 1.610 / 2.187 | 1.610 / 2.504 |
| Heston+NN Indep | 1.199 / 1.291 | 1.171 / 1.745 | 1.171 / 2.004 |
| Heston+NN Seq | 1.323 / 1.406 | 1.313 / 1.763 | 1.313 / 2.031 |
| Pure NN Seq | 1.580 / 1.737 | 1.653 / 2.276 | 1.653 / 2.759 |
| **HestonFeature Seq** | **0.769 / 0.865** | **0.682** / 1.910 | **0.682** / 2.585 |

**What this shows.**
- Same-day: HestonFeature is the clear winner on both IS and OOS.
- One and five days ahead: HestonFeature still has by far the lowest IS error, but Heston+NN has lower OOS error. At five days HestonFeature's OOS error is about 3.8 times its IS error, the largest gap of any framework. The extra flexibility that wins same-day overfits at forecasting horizons.

**Training longer made HestonFeature worse out of sample.** Comparing the two Wright runs:

| | 200 epochs, batch 64 (Week 17) | 800 epochs, batch 32 (Week 18) |
|---|---|---|
| HestonFeature, 1-day: IS / OOS | 0.779 / **1.640** | 0.682 / 1.910 |
| Heston+NN Seq, 1-day: IS / OOS | 1.361 / 1.753 | 1.313 / **1.763** |
| HestonFeature, 5-day: IS / OOS | 0.736 / 2.300 | 0.682 / 2.585 |
| Heston+NN Seq, 5-day: IS / OOS | 1.355 / **1.976** | 1.313 / **2.031** |

At the reduced settings HestonFeature also beat Heston+NN one day ahead (1.640 vs 1.753); at the paper's settings it did not. Going from 200 to 800 epochs lowered HestonFeature's IS error and raised its OOS error at both horizons, while Heston+NN barely moved. This was the first sign that HestonFeature overfits with more training; Job 58 later confirmed it directly (100 to 200 epochs per day beat 800). So when Week 17 numbers are quoted (for example HestonFeature's five-day OOS of 2.300), they come from the shorter training run.

**How to read the comparison.** The frameworks train on different targets. BS+NN and Heston+NN (both modes) learn the *residual* (market IV minus the model's IV), while Pure NN and HestonFeature learn *market IV itself*. Every RMSE above is still measured on market IV: for the residual frameworks the model's IV is added back to the network's output before the error is computed. So the numbers are directly comparable; what differs is how much of the answer each network has to learn on its own.

One more detail that matters at the forecasting horizons: for the test day (t+1 or t+5), the frameworks that use a model IV use that test day's own `sigma_bs` or `sigma_heston`, either added back (residual frameworks) or as an input (HestonFeature). Pure NN uses no model IV.

That overfitting is what the next phase set out to fix.

Code: [`notebooks/08_week17_framework_comparison.ipynb`](notebooks/08_week17_framework_comparison.ipynb), [`notebooks/cluster_jobs/01_jiang_battery/`](notebooks/cluster_jobs/01_jiang_battery/). Figures: [`figures/week_17/`](figures/week_17/), [`figures/week_18/`](figures/week_18/).

## 4. Overfitting study: dropout, a smaller network, a larger network (Weeks 18 to 19)

All at the five-day horizon.

| Change | Effect |
|---|---|
| Dropout p = 0.1 / 0.2 / 0.3 (Jiang's network) | Shrinks the IS to OOS gap sharply, but raises OOS error in every framework |
| Smaller (16, 8) network | Small OOS gains for the Heston frameworks (HestonFeature 2.585 to 2.453) |
| Larger (128, 64, 32, 16) network, no dropout | Larger IS to OOS gap than Jiang's network |
| Larger network, p = 0.02 | Best OOS so far for HestonFeature (**2.397**) and Heston+NN Seq (1.945) |
| Larger network, p = 0.4 | Smallest gap, but OOS error roughly doubles |

**Takeaways.** A small gap is not the goal in itself: heavy dropout shrinks it by hurting the in-sample fit, not by forecasting better. The larger network with light dropout gave the best forecasts, and **HestonFeature with (128, 64, 32, 16) and p = 0.02 (OOS 2.397) became the control for everything that follows.**

Code: [`notebooks/09_week18_19_dropout_and_complexity_analysis.ipynb`](notebooks/09_week18_19_dropout_and_complexity_analysis.ipynb), [`notebooks/cluster_jobs/02_overfitting_study/`](notebooks/cluster_jobs/02_overfitting_study/). Figures: [`figures/week_18/`](figures/week_18/), [`figures/week_19/`](figures/week_19/) (for example `w19_forest_is_oos_intervals_heston_family_five_day_ahead.png`).

## 5. The calibration problem (Weeks 19 to 20)

**Concern.** HestonFeature depends on `sigma_heston`, which depends on calibrating five Heston parameters each day. Prof. Schafer pointed out that the Heston fitting surface can be degenerate: different parameter sets can fit a day's prices almost equally well.

**How we calibrated: a warm start.** Each day's optimizer starts from the *previous day's* fitted parameters, on the reasoning that the market changes little overnight. This is fast and keeps the parameters smooth over time. The risk is that if yesterday's solution sits in the wrong valley of the fitting surface, today's search starts in that valley and may never leave it.

**How we checked (Jobs 13 to 15).** On 50 days we refitted from 10 independent starting points spread across the parameter bounds (a "multistart") and compared the best of the 10 with the warm-start fit.
- **Puts.** The multistart found a better fit on 46 of 50 days, with more than a 5% improvement on about a quarter of days, so the warm start often gets stuck in a local minimum.
- **Calls.** Almost no improvement from restarting.
- **Equal fits, different parameters.** On some days, parameter vectors far apart gave nearly the same fit. That is non-identifiability: the prices cannot tell those parameter sets apart, however good the optimizer is.
- **Follow-up.** We grouped the 10 solutions into distinct valleys and evaluated the fit along the straight line between two valleys, to see whether a real ridge separates them. Many days showed one, but the grouping threshold was close to the optimizer's own noise, so we treat this part as suggestive.

The literature on Heston calibration reports the same issues (non-uniqueness, flat directions, local minima).

**Decision.** Rather than make the optimizer better, find a way to describe each day's market with a small set of stable, learned features that do not require calibration. Prof. Schafer proposed learning such features from simulated Heston data. Route 1 (Section 6) is how we first interpreted that proposal; Route 2 (Section 7) is the approach he actually intended.

Code: [`notebooks/cluster_jobs/03_calibration_diagnostics/`](notebooks/cluster_jobs/03_calibration_diagnostics/).

## 6. Route 1, our first interpretation: an autoencoder on the option surface (Week 20)

**Idea.** Learn a compressed coordinate system for Heston-shaped option surfaces, so that two parameter sets that produce the same surface map to the same features.

1. Sample about 1,000 Heston parameter sets with Latin Hypercube Sampling, simulate paths, and price calls and puts on a fixed 391-point grid of moneyness by maturity (bounds chosen so a real day needs only about 3.6% extrapolation).
2. Train one autoencoder for calls and one for puts (391 to 256 to **6** to 256 to 391) to reconstruct the surface.
3. For each real day, interpolate the de-Americanized prices onto the grid, encode, and add the 6 numbers to HestonFeature's inputs.

**Result.** OOS 2.30 vs 2.40 for HestonFeature, winning on 55% of days. But most of the gap came from the March 2020 crash: trimming the worst 5% of days cut it from 0.106 to 0.037, and it is a single seed.

**Why we moved on.** When we discussed the results, it became clear that Prof. Schafer had meant something different: learn from the **history of the underlying price**, not from the option surface. The difference matters. A surface autoencoder describes *today's* volatility smile, which is close to what `sigma_heston` already gives the network. A price history carries information the IV model never sees: how volatile the market has been and how quickly that volatility reverts.

Code: [`notebooks/10_week20_21_heston_autoencoder_and_cnn.ipynb`](notebooks/10_week20_21_heston_autoencoder_and_cnn.ipynb), [`notebooks/cluster_jobs/04_surface_autoencoder/`](notebooks/cluster_jobs/04_surface_autoencoder/). Figures: [`figures/week_20/`](figures/week_20/).

## 7. Route 2, the intended approach: a CNN that reads a price history (Weeks 21 to 22)

**Idea.** Train a network to infer the Heston parameters that generated a price path, then apply it to real S&P 100 history and keep its internal 6-node bottleneck as features.

**Training data (Job 30).** About 3 million Heston parameter sets (Latin Hypercube Sampling), one simulated 1,008-day price path each; shorter windows (756, 504, 252 days) are prefixes of the same paths. The labels are the five true parameters, known exactly because the data are simulated.

**How we measure how well a parameter is learned: variance explained.** For each parameter,

```
variance explained = 1 - (test RMSE / floor)^2,   floor = (upper bound - lower bound) / sqrt(12)
```

The floor is the standard deviation of a uniform distribution over the parameter's sampling range. Because Latin Hypercube Sampling draws each parameter uniformly within its bounds, the floor is the RMSE of a network that learned nothing and always predicts the middle of the range. So 0% means no better than that guess, and 100% means perfect recovery. (For example, kappa is sampled on [0, 2], so its floor is 2 / sqrt(12) = 0.577.)

**What we varied, one change at a time (Jobs 21 to 53).**

| Change | Effect |
|---|---|
| Price scaled to start at 1 instead of 100 | Large gain (scale matters for training) |
| Adding squared returns divided by dt (an annualized daily variance) as a second channel | Real, consistent gain, mainly theta and v0 |
| Deeper dense networks | No help |
| 1D CNN with dilated convolutions | Best result on **rho** (about 24% vs 17% for dense networks): convolutions read price and variance at the same moment |
| Longer window | Strongest lever: mean 30.8% (252 days), 39.7% (504), 52.3% (1,008) |
| Wider kernel (3, 9, 15) | Smaller, consistent gains |
| Realized-variance channels (5-day, 60-day, change in their gap) | Helped in isolation, but needed a trimmed window that cost about as much as they gained |

**Winner: Job 50.** 1,008-day window, 2 channels, kernel 15, mean variance explained 57.7%. Job 51 (with realized-variance channels, 56.6%) is kept as a second candidate.

**Which parameters can be learned.** For the deployed model (Job 50): v0 81.6%, xi 73.4%, theta 67.8%, rho 43.7%, and **kappa 22.2%**. v0 is easy at every window length (about 75 to 82%) and is the one parameter a longer window does not help, since it is the variance at the start of the path. kappa (mean-reversion speed) is always the hardest: under 10% with 252 or 504 days, 22% only with the full 1,008 days. It is hard to read from four years of prices, the same weak identification that troubled calibration.

The actual-vs-predicted scatter plots show the same ranking visually ([`figures/week_21/`](figures/week_21/) and [`figures/week_22/`](figures/week_22/), files `predvsactual_*.png` and `C_actual_vs_fitted_*.png`). For v0, xi and theta the points cluster around the 45-degree line. For kappa they form a wide, nearly flat band near the middle of the range (completely flat with short windows), which is what a network that has learned little about kappa looks like: it falls back on predicting close to the average.

**Deployment (Jobs 54 to 55).** For each real trading day, take the previous 1,008 days of S&P 100 closes, compute the channels, run the network, and keep the 6 bottleneck activations (`cnn_z0` to `cnn_z5`). They are the same for every option on that day.

Code: [`notebooks/10_week20_21_heston_autoencoder_and_cnn.ipynb`](notebooks/10_week20_21_heston_autoencoder_and_cnn.ipynb), [`notebooks/11_week21_22_cnn_architecture_search.ipynb`](notebooks/11_week21_22_cnn_architecture_search.ipynb), [`notebooks/cluster_jobs/05_cnn_param_recovery/`](notebooks/cluster_jobs/05_cnn_param_recovery/). Figures: [`figures/week_21/`](figures/week_21/), [`figures/week_22/`](figures/week_22/).

## 8. Do the CNN features improve forecasts? (Weeks 23 to 25)

**First test (Job 56), five days ahead, the Section 4 control.**

| | IS | OOS |
|---|---|---|
| Control (HestonFeature) | 1.134 | **2.397** |
| + CNN features | 1.078 | 2.546 |
| + CNN with realized variance | 1.089 | 2.648 |

Better in-sample, worse out-of-sample: the features made overfitting worse. The gap was already there in the year before the March 2020 crash, so it is not a crash artifact.

**Placebo (Job 57).** Six columns of random numbers, constant within each day, in otherwise identical training: OOS 4.11, far worse than the real features. So the network does use the CNN features differently from noise; the training setup is what overfits.

*Why the placebo should not have hurt, and why it did (understood later, in Week 25).* Columns of pure noise carry no signal, so the network has no reason to put weight on them: the in-sample fit should be about the same as the control's, and so should the out-of-sample error. Instead the out-of-sample error was far worse. The Week 25 tests point to two likely reasons:
- **Mini-batch training noise.** Random mini-batches and dropout push weight onto the new columns even when that does not help the fit. Even after tuning, the placebo's out-of-sample RMSE was still 0.67 worse than the control's with mini-batch training (Week 24), and extra mini-batch training made it worse again (Job 66). With full-batch steps and dropout off (Jobs 67 to 69), its out-of-sample RMSE was only 0.008 to 0.13 worse than that of the control trained the same way.
- **Day t versus day t+5 values.** The network is fitted with day t's random values but tested on day t+5's, which are new draws, so any weight it does put on them adds noise to the forecast. Job 70 tests this directly.

**Tuning (Jobs 58 to 65, per Prof. Schafer).** Simplify the forecasting network until the control and placebo behave, then retest.
- 50 epochs per day beat 800 (control OOS 2.195 vs 2.404 at p = 0.02), and the network was most robust to useless inputs at (128, 64, 32, 16) with light dropout; smaller networks were hurt more by the placebo.
- The **placebo penalty** (placebo OOS minus control OOS) became the selection metric, since a small IS to OOS gap can come from underfitting.
- The CNN beat the control in only one of six tuned configurations ((128, 64, 32, 16), p = 0.1, by 0.12), and **over 6 seeds this did not replicate**: the average difference was -0.06 (95% interval -0.37 to +0.26). At that setting the seed-to-seed spread is about 0.30, so a 0.1 effect would need about 70 seeds to detect. At (16, 8), p = 0.02 the spread is only 0.08, and there the CNN was reliably *worse* than the control (+0.33, in all 6 seeds).

### The zero-weight add-on test (Jobs 66 to 70, Prof. Schafer's proposal)

**Idea.** If a network already fits the data, adding an input it does not need should not make it worse: the network can leave that input's weights at zero. So start from the control's own fitted network, add the new inputs with weights of *exactly zero*, keep training, and watch whether the new inputs earn weight and whether that helps. Because the new weights start at zero, every arm begins as an exact copy of the control (checked in code on every day).

**The arms.** All use HestonFeature, five days ahead, and the same per-day procedure.

| Arm | Starting point for day t | Inputs | Purpose |
|---|---|---|---|
| **Control** | Sequential chain: day t-1's weights, trained 50 epochs on day t | moneyness, maturity, `sigma_heston` | The baseline. Its day-t weights are saved. |
| **Control, continued** | Control's day-t weights | same 3 inputs | Same extra training, no new inputs: separates the effect of extra training from the effect of new inputs |
| **Placebo** | Control's day-t weights + 6 new columns at zero | + 6 random numbers, constant within each day | What new inputs with no information do |
| **Treatment: CNN** | Control's day-t weights + 6 new columns at zero | + `cnn_z0` to `cnn_z5` | The test |
| **Treatment: CNN with realized variance** | same | + `cnn_rv_z0` to `cnn_rv_z5` | The test, second feature set |

Each day is run separately: the new columns start again at zero every day, and every arm's day-t weights are evaluated on day t+5. The comparison that answers the question is **treatment minus control, continued**, at the same amount of extra training.

**Round 1 (Job 66): extra training as in the control.** 100 more epochs with mini-batches of 32, dropout on. Every arm got *worse* than the control, in-sample as well as out-of-sample. A worse in-sample fit means this was training noise, not overfitting. Random mini-batches, dropout and the optimizer's restart push the new weights away from zero even when that does not help.

**Round 2 (Jobs 67 to 69): stable extra training.** Full-batch steps (the whole day's data at once), dropout off, learning rate 1e-4, measured every 25 steps up to 500 (Job 67 went to 2,000) across 7 network configurations. Now in-sample error falls for every arm, as it should. Results at +500 steps:
- **Treatments vs control, continued.** The CNN arms are within about ±0.015 OOS in every configuration, with no consistent sign, and the two CNN feature sets are nearly identical to each other. Their in-sample gains also match the placebo's. The new inputs add fitting flexibility, not information.
- **Placebo vs control, continued.** Worse OOS by +0.008 to +0.016 at dropout 0.02, and by up to +0.13 at dropout 0.1. Our explanation: the network fits day t with day t's random values but is tested on day t+5, whose random values are new. The CNN values change slowly from day to day, so the same weights still fit. **Job 70** (in progress) tests this directly by re-scoring the placebo with day t's values held fixed on day t+5.
- **Side finding: extra training alone helps.** Control, continued has lower OOS error than the control in every configuration, by about 0.02 to 0.08 at dropout 0.02 and a great deal at high dropout (for example 2.98 to 2.13 for (128, 64, 32, 16) at p = 0.1). After it, every configuration lands between about 2.04 and 2.13.

**Where this leaves us.** Within one day's fit, a feature that is the same for every option on that day can only shift the network's internal offsets (biases), which the network can already adjust on its own. That is why the new columns behave like extra flexibility rather than new information. A design that refits each day separately therefore cannot show whether the CNN features carry information; testing that needs a design that learns how the feature relates to IV *across* days.

Code: [`notebooks/12_week23_24_cnn_feature_ablations.ipynb`](notebooks/12_week23_24_cnn_feature_ablations.ipynb), [`notebooks/13_week25_zero_weight_addon_test.ipynb`](notebooks/13_week25_zero_weight_addon_test.ipynb), [`notebooks/cluster_jobs/06_cnn_feature_ablation/`](notebooks/cluster_jobs/06_cnn_feature_ablation/), [`notebooks/cluster_jobs/07_zero_weight_addon_test/`](notebooks/cluster_jobs/07_zero_weight_addon_test/).
