# 06 — Do the CNN features improve forecasts? (Weeks 23–24)

**Overview section:** 8. Do the CNN features improve forecasts?

All jobs: HestonFeature, sequential, five days ahead. The only difference between arms is the extra input columns.

| Folder | Job | Why it is here |
|---|---|---|
| `job56_cnn_vs_control/` | 56 | First test: control 2.397 vs + CNN 2.546 vs + CNN with RV 2.648 (OOS) |
| `job57_placebo/` | 57 | Placebo: 6 random columns constant within each day, OOS 4.11 |
| `job58_epoch_dropout_sweep/` | 58 | First tuning sweep of control and placebo, and the placebo-penalty metric |
| `job63_cnn_at_tuned_settings/` | 63 | CNN arms at the tuned settings: one apparent gain |
| `job64_seed_replication/` | 64 | Six seeds: that gain did not replicate |

Jobs 61, 62 and 65 (further tuning sweeps) are listed in `JOB_INDEX.md`.
