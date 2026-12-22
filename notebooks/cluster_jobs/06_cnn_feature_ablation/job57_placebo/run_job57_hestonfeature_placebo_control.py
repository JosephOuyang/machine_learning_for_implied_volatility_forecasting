#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 57: placebo for Job 56 (Section 8)
# Arm:     HestonFeature + 6 columns of random N(0, 1) numbers, one draw per trading day shared by
#          every option that day: the same structure as the CNN features, with no information.
#          Everything else identical to Job 56 (800 epochs kept on purpose for comparability).
# Result:  OOS 4.11, far worse than the CNN arms (2.55, 2.65) and the control (2.40).
# Needs jiang_common.py in the same folder on the cluster (see ../../shared/jiang_common.py).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
run_job57_hestonfeature_placebo_control.py
============================================
Job 57: placebo control for Job 56's HestonPlusCNN / HestonPlusCNNRV runs.

Isolates whether the OOS degradation seen with the real CNN-derived
features (Job 56) is specific to what those features encode, or whether
ANY extra day-constant input dimensions added to this training setup
(tiny per-day training sets, no weight decay, only dropout=0.02, a
persistent sequentially-warm-started network) would produce the same
damage on their own.

  HestonPlusPlacebo_sequential_five_day_ahead
    features = (moneyness, tau, sigma_heston, rand_z0..rand_z5), in_dim=9.
    rand_z0..rand_z5 are pure Gaussian noise (mean 0, std 1), drawn ONCE
    PER TRADING DAY and broadcast identically to every option row on that
    day -- replicating the one structural property of the real CNN
    features that matters for this test (day-constant, zero within-day
    variance, so the network can only ever use them as a coarse whole-day
    level shift, same as cnn_z*/cnn_rv_z*), while containing NO real
    information whatsoever by construction.

IDENTICAL TRAINING CONDITIONS TO JOB 56 AND THE HestonFeature CONTROL,
DELIBERATELY, so the comparison is a clean single-variable test:
label_col="label_pure_nn", sigma_model_col=None, training_mode=
"sequential", horizon="five_day_ahead", hidden_sizes=(128,64,32,16),
dropout_p=0.02, N_EPOCHS=800 (jiang_common.py's unmodified default --
NOT reduced, even though future jobs may move to fewer epochs for
speed, because this job's entire value depends on being comparable to
the already-completed 800-epoch runs).

HOW TO READ THE RESULT:
  If HestonPlusPlacebo's OOS RMSE is close to HestonPlusCNN/CNNRV's
  (both meaningfully worse than the Heston-only control), that points
  to a GENERIC capacity/overfitting problem in the training design
  itself -- any 6 extra day-constant dimensions would do this, not
  something specific to the CNN's bottleneck. That would be a
  FIXABLE, architecture-level finding, not evidence the compressed-
  features idea itself is unsound.
  If HestonPlusPlacebo's OOS RMSE stays close to the Heston-only
  control instead, that argues the real CNN features are doing
  something actively worse than generic noise -- a more serious
  problem specific to what the CNN encodes.

Reuses jiang_common.run_framework UNCHANGED, same as Job 56.

USAGE
-----
    python run_job57_hestonfeature_placebo_control.py \
        --data /path/to/amer_with_labels.csv \
        --outdir /path/to/project/57 --seed 42

OUTPUT (same two-file convention as Job 56 / Job 20):
  results_HestonPlusPlacebo_sequential_five_day_ahead.json
  table6_HestonPlusPlacebo_sequential_five_day_ahead.json
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

import jiang_common as jc


PLACEBO_LATENT_DIM = 6
FRAMEWORK = "HestonPlusPlacebo_sequential_five_day_ahead"

REQUIRED_COLS = [
    "date", "moneyness", "tau", "sigma_market",
    "sigma_bs", "sigma_heston",
    "label_bs_nn", "label_heston_nn", "label_pure_nn",
    "moneyness_bucket", "cp_flag",
]


def load_data(path, seed):
    if not os.path.exists(path):
        sys.exit(f"ERROR: data file not found: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(
            "ERROR: amer_with_labels.csv is missing required columns: "
            f"{missing}\n"
            "  - sigma_heston is needed for the HestonPlusPlacebo input.\n"
            "  - cp_flag is needed for the Table 6 Call/Put split.\n"
            "  - moneyness_bucket is needed for ITM/ATM/OTM."
        )

    df["cp_flag"] = df["cp_flag"].astype(str).str.strip().str.upper().str[0]
    bad = set(df["cp_flag"].unique()) - {"C", "P"}
    if bad:
        sys.exit(f"ERROR: cp_flag has unexpected values: {bad} (want C/P)")

    # ---- generate the placebo features: ONE draw per unique trading day,
    # broadcast identically to every row on that day (the day-constant
    # property being isolated). Pure standard-normal noise -- no
    # relationship to sigma_market or anything else in the dataframe.
    # KEY: 6 random numbers per trading day, broadcast to every option on that day.
    rng = np.random.default_rng(seed)
    unique_dates = np.sort(df["date"].unique())
    rand_cols = [f"rand_z{i}" for i in range(PLACEBO_LATENT_DIM)]
    placebo_df = pd.DataFrame(
        rng.standard_normal((len(unique_dates), PLACEBO_LATENT_DIM)),
        columns=rand_cols,
    )
    placebo_df.insert(0, "date", unique_dates)
    n_before_cols = df.shape[1]
    df = df.merge(placebo_df, on="date", how="left")
    assert df.shape[1] == n_before_cols + PLACEBO_LATENT_DIM
    assert not df[rand_cols].isna().any().any(), (
        "placebo merge produced NaNs -- every date in df should have "
        "gotten a draw")

    # sanity check: confirm day-constant property actually holds (every
    # row sharing a date has IDENTICAL placebo values, matching how
    # cnn_z*/cnn_rv_z* were broadcast in Job 54/55)
    per_day_std = df.groupby("date")[rand_cols].std()
    assert (per_day_std.fillna(0) < 1e-12).all().all(), (
        "placebo features are not day-constant -- broadcast failed")

    print(f"Generated {PLACEBO_LATENT_DIM} placebo (pure noise) columns, "
          f"seed={seed}, one draw per of {len(unique_dates):,} unique "
          f"trading days, confirmed day-constant across all rows.")

    return df, rand_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="Path to the BASE amer_with_labels.csv (not a "
                         "CNN-augmented file -- this job generates its own "
                         "placebo features).")
    ap.add_argument("--outdir",
                    default="/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/57")
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--batchnorm", action="store_true")
    ap.add_argument("--hidden", default="128,64,32,16",
                    help="Comma-separated hidden layer widths "
                        "(default matches Week 19 complex architecture).")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for the placebo noise draw (NOT the "
                         "training seed, which is jiang_common.SEED and "
                         "is unaffected by this).")
    args = ap.parse_args()

    hidden_sizes = tuple(int(x) for x in args.hidden.split(","))
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Framework  : {FRAMEWORK}")
    print(f"Device     : {jc.describe_device()}")
    print(f"Data       : {args.data}")
    print(f"Out dir    : {args.outdir}")
    print(f"Hidden     : {args.hidden}")
    print(f"Dropout    : {args.dropout}")
    print(f"BatchNorm  : {args.batchnorm}")
    print(f"Noise seed : {args.seed}")
    print(f"N_EPOCHS   : {jc.N_EPOCHS} (jiang_common default -- unchanged, "
          f"for direct comparability to Job 56's 800-epoch runs)", flush=True)

    df, rand_cols = load_data(args.data, args.seed)
    n_days = df["date"].nunique()
    print(f"Loaded {len(df):,} rows across {n_days:,} trading days", flush=True)

    # Same inputs as the CNN arms, with noise in place of cnn_z.
    feature_cols = ["moneyness", "tau", "sigma_heston"] + rand_cols
    in_dim = len(feature_cols)
    print(f"Feature columns: {feature_cols}  (in_dim={in_dim})", flush=True)

    t0 = time.perf_counter()
    daily, mean_oos = jc.run_framework(
        df,
        label_col="label_pure_nn",
        fw_name="HestonPlusPlacebo",
        sigma_model_col=None,
        training_mode="sequential",
        out_dir=args.outdir,
        horizon="five_day_ahead",
        in_dim=in_dim,
        feature_cols=feature_cols,
        dropout_p=args.dropout,
        use_batchnorm=args.batchnorm,
        hidden_sizes=hidden_sizes,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    # ---------- FILE 1: Table 5 Panel D ----------
    mean_ins = float(np.mean([r["insample_rmse_pct"] for r in daily]))
    results_obj = {
        "framework": FRAMEWORK,
        "spec": {
            "label_col": "label_pure_nn", "fw_name": "HestonPlusPlacebo",
            "sigma_model_col": None, "training_mode": "sequential",
            "horizon": "five_day_ahead", "in_dim": in_dim,
            "placebo_noise_seed": args.seed,
        },
        "feature_cols": feature_cols,
        "regularization": {
            "hidden_sizes": list(hidden_sizes),
            "dropout_p": args.dropout,
            "batchnorm": args.batchnorm,
        },
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "elapsed_minutes": round(elapsed_min, 1),
        "mean_insample_rmse_pct": mean_ins,
        "mean_outofsample_rmse_pct": mean_oos,
        "daily": daily,
    }
    p1 = jc.save_json(args.outdir, f"results_{FRAMEWORK}", results_obj)

    # ---------- FILE 2: Table 6-style Call/Put x bucket ----------
    table6 = jc.aggregate_callput(daily)
    table6_obj = {
        "framework": FRAMEWORK,
        "description": (
            "Sample-averaged out-of-sample RMSE (%) by Call/Put x moneyness "
            "bucket (Jiang Table 6 layout), 5-day-ahead horizon. Placebo "
            "control: 6 pure-noise, day-constant features in place of the "
            "real CNN bottleneck."
        ),
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "table6_summary": table6,
        "daily_callput_bucket_rmses": [
            {"date": r["date"], "callput_bucket_rmses": r["callput_bucket_rmses"]}
            for r in daily
        ],
    }
    p2 = jc.save_json(args.outdir, f"table6_{FRAMEWORK}", table6_obj)

    print(f"\nDONE in {elapsed_min:.1f} min")
    print(f"  wrote {p1}")
    print(f"  wrote {p2}")
    print(f"\n  mean in-sample  RMSE: {mean_ins:.3f}%")
    print(f"  mean out-sample RMSE: {mean_oos:.3f}%  (Table 5 Panel D)")


if __name__ == "__main__":
    main()
