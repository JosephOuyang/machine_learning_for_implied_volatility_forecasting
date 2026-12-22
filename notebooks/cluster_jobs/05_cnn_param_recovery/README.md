# 05 — CNN that learns Heston parameters from price history, Route 2 (Weeks 21–23)

**Overview section:** 7. Route 2, the intended approach.

The network reads a simulated price path and predicts the five Heston parameters that generated it. Quality is variance explained per parameter (overview Section 7). The full list of the 40 training jobs is in `JOB_INDEX.md`; the folders here are the ones that changed the design.

| Folder | Job | Why it is here |
|---|---|---|
| `job30_master_dataset/` | 30 | The training data every CNN used: about 3M Latin Hypercube parameter sets, one 1,008-day path each, with 756/504/252-day prefixes |
| `job38_squared_returns_over_dt/` | 38 | The input change that mattered most for the dense network: squared returns divided by dt as an annualized daily variance channel |
| `job44_first_cnn/` | 44 | The first 1D CNN: best rho recovery of any design |
| `job50_kernel_sweep_winner/` | 50 | The deployed model: 1,008-day window, kernel 15, mean variance explained 57.7% |
| `job51_rv_channels/` | 51 | The realized-variance version (56.6%), kept as a second candidate |
| `job54_55_deploy_cnn_features/` | 54, 55 | Applies Jobs 50 and 51 to real S&P 100 history to produce the `cnn_z` and `cnn_rv_z` features |
