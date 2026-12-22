# 04 — Surface autoencoder, Route 1 (Week 20)

**Overview section:** 6. Route 1, our first interpretation.

**What these jobs did.**
- **Job 16:** generated about 4M synthetic option-price vectors on a fixed 391-point moneyness-by-maturity grid from about 1,000 Latin Hypercube Heston parameter sets.
- **Jobs 17–18:** trained call and put autoencoders (391 to 256 to 6 to 256 to 391).
- **Job 19:** encoded every real trading day's surface into 6 features per option type.
- **Job 20:** forecasting test, five days ahead: HestonPlusAE OOS 2.30 vs HestonFeature 2.40 (gap mostly from March 2020, single seed).

**Code to be added** (on the cluster, not yet copied): `generate_heston_autoencoder_dataset.py`, the Job 17–18 training scripts, the Job 19 deployment script, `run_job_5day_ae.py`, and their `submit.sh` files. The grid design is in `notebooks/10_week20_21_heston_autoencoder_and_cnn.ipynb` (Cells 20.1–20.2d).
