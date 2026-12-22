# 03 — Calibration diagnostics (Weeks 19–20)

**Overview section:** 5. The calibration problem.

**What these jobs did.**
- **Job 13 (to confirm):** on 50 days, compared our warm-started Heston calibration with the best of 10 random restarts. Puts: restarts found a better fit on 46 of 50 days. Calls: almost no improvement.
- **Job 14:** reran the multistart saving all 10 solutions and grouped them into distinct valleys.
- **Job 15:** evaluated the fit along the line between two valleys to check for a ridge between them.

**Code to be added** (on the cluster, not yet copied): `diagnostic_multistart.py`, `calibrate_and_cluster.py`, `ridge_scan.py` and their `submit.sh` files.
