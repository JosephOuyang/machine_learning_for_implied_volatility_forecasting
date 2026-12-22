# 02 — Overfitting study (Weeks 18–19)

**Overview section:** 4. Overfitting study.

**What these jobs did.** At the five-day horizon: dropout 0.1 / 0.2 / 0.3 on Jiang's network, a smaller (16, 8) network, and a larger (128, 64, 32, 16) network at dropout 0 / 0.02 / 0.4. The larger network at p = 0.02 gave HestonFeature's best OOS RMSE (2.397), which became the control for all later experiments.

**Code to be added** (on the cluster, not yet copied): the Week 18 baseline, simpler-network and dropout jobs, and the Week 19 complexity and dropout jobs. Analysis is in `notebooks/09_week18_19_dropout_and_complexity_analysis.ipynb`.
