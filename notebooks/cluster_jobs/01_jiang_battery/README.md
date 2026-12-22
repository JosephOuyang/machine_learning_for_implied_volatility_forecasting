# 01 — Jiang replication battery (Weeks 17–18)

**Overview section:** 3. The full replication battery on the cluster.

**What these jobs did.** Reran all 18 framework-horizon combinations (BS+NN, Heston+NN in independent and sequential modes, Pure NN and HestonFeature sequential, each same-day, one day ahead and five days ahead), first at reduced settings (200 epochs, batch 64) and then at the paper's settings (800 epochs, batch 32).

**Code to be added** (on the cluster, not yet copied):
- `job01_same_day_battery/`: `run_job.py`, `submit.sh`, `jiang_common.py`
- `job02_ahead_battery/`: `run_job_ahead.py`, `submit_ahead.sh`
- `five_day_batch/`: `run_job_5day.py`, `submit_5day.sh`

`jiang_common.py` from these jobs is the original version of the shared library used by every later forecasting job.
