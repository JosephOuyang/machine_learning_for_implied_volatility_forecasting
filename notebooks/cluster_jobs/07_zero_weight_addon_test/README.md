# 07 — The zero-weight add-on test (Week 25)

**Overview section:** 8, "The zero-weight add-on test".

Start each day from the control's own fitted network, add the new inputs with weights of exactly zero (so every arm starts as an exact copy of the control), train further, and compare against the control trained further with no new inputs.

| Folder | Job | Why it is here |
|---|---|---|
| `job66_zero_weight_start/` | 66 | Saves the control's weights for every day and runs the first round (mini-batch extra training): every arm got worse |
| `job67_stable_extra_stage/` | 67 | Stable extra training (full batch, dropout off, small learning rate), with the control-continued arm |
| `job68_69_fine_steps_all_configs/` | 68, 69 | Every 25 steps to +500, across 7 network configurations |
| `job70_fixed_placebo/` | 70 | Re-scores OOS with day t's feature values held fixed on day t+5 (in progress) |
