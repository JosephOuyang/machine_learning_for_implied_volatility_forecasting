#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 56: first test of the CNN features (overview Section 8)
# Arms:    HestonFeature + cnn_z0..5 (Job 54) and HestonFeature + cnn_rv_z0..5 (Job 55).
#          The control is the Week 19 HestonFeature run with the same settings: (128, 64, 32, 16),
#          dropout 0.02, sequential, five days ahead, 800 epochs per day.
# Result:  OOS 2.546 and 2.648 vs control 2.397; in-sample better (1.078, 1.089 vs 1.134): overfitting.
# Needs jiang_common.py in the same folder on the cluster (see ../../shared/jiang_common.py).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
run_job56_hestonfeature_cnn_compare.py
=======================================
Job 56: isolate the effect of the two CNN-compressed feature sources,
mirroring Job 20's run_job_5day_ae.py structure and conventions exactly
(same repo, same jiang_common.py, same Week 19 complex architecture).

Two SEQUENTIAL five-day-ahead HestonPlusX frameworks, both otherwise
identical to Job 20's HestonPlusAE recipe:

  1. HestonPlusCNN_sequential_five_day_ahead
       features = (moneyness, tau, sigma_heston, cnn_z0..cnn_z5), in_dim=9.
       CNN features from Job 50's plain 2-channel CNN (project 54's
       amer_with_cnn_features.csv).

  2. HestonPlusCNNRV_sequential_five_day_ahead
       features = (moneyness, tau, sigma_heston, cnn_rv_z0..cnn_rv_z5), in_dim=9.
       CNN features from Job 51's RV-augmented CNN (project 55's
       amer_with_cnn_rv_features.csv).

Both use label_col="label_pure_nn" and sigma_model_col=None -- direct
prediction of sigma_market, NOT an additive residual correction on top
of sigma_heston (that "model-boosted" mechanic is a DIFFERENT framework
family; HestonFeature uses sigma_heston purely as an input feature).
Same convention as Job 20's AEOnly/HestonPlusAE, confirmed directly from
run_job_5day_ae.py.

UNLIKE Job 20's ae_z* coalescing (call/put-specific, from Job 19's
separate call/put autoencoders): Job 54/55's CNN features are ONE
market-level value per trading day, already broadcast identically to
every row (call and put alike) for that day -- no coalescing needed.

Reuses jiang_common.run_framework UNCHANGED, same as Job 20.

USAGE
-----
    python run_job56_hestonfeature_cnn_compare.py \
        --framework HestonPlusCNN_sequential_five_day_ahead \
        --outdir /path/to/project/56 --hidden 128,64,32,16 --dropout 0.02

OUTPUT (per framework, into --outdir), same two-file convention as Job 20:
  results_<framework>.json : spec, regularization, device, elapsed time,
                             mean in-sample + mean out-of-sample RMSE,
                             daily records.
  table6_<framework>.json  : sample-averaged Call/Put x moneyness-bucket
                             summary (Jiang Table 6 layout).
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

import jiang_common as jc


CNN_LATENT_DIM = 6

FRAMEWORKS = {
    "HestonPlusCNN_sequential_five_day_ahead": dict(
        # KEY: predicts market IV directly (no residual); the ONLY difference from the control is the 6 extra columns.
        label_col="label_pure_nn", fw_name="HestonPlusCNN", sigma_model_col=None,
        training_mode="sequential", horizon="five_day_ahead",
        in_dim=3 + CNN_LATENT_DIM,
        feature_cols=["moneyness", "tau", "sigma_heston"]
                     + [f"cnn_z{i}" for i in range(CNN_LATENT_DIM)],
        cnn_cols=[f"cnn_z{i}" for i in range(CNN_LATENT_DIM)],
        default_data="/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/54/amer_with_cnn_features.csv",
    ),
    "HestonPlusCNNRV_sequential_five_day_ahead": dict(
        label_col="label_pure_nn", fw_name="HestonPlusCNNRV", sigma_model_col=None,
        training_mode="sequential", horizon="five_day_ahead",
        in_dim=3 + CNN_LATENT_DIM,
        feature_cols=["moneyness", "tau", "sigma_heston"]
                     + [f"cnn_rv_z{i}" for i in range(CNN_LATENT_DIM)],
        cnn_cols=[f"cnn_rv_z{i}" for i in range(CNN_LATENT_DIM)],
        default_data="/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/55/amer_with_cnn_rv_features.csv",
    ),
}

BASE_REQUIRED_COLS = [
    "date", "moneyness", "tau", "sigma_market",
    "sigma_bs", "sigma_heston",
    "label_bs_nn", "label_heston_nn", "label_pure_nn",
    "moneyness_bucket", "cp_flag",
]


def load_data(path, cnn_cols):
    if not os.path.exists(path):
        sys.exit(f"ERROR: data file not found: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])

    missing = [c for c in BASE_REQUIRED_COLS + cnn_cols if c not in df.columns]
    if missing:
        sys.exit(
            "ERROR: data file is missing required columns: "
            f"{missing}\n"
            "  - cnn_z*/cnn_rv_z* come from Job 54/55's amer_with_cnn_"
            "features.csv / amer_with_cnn_rv_features.csv -- confirm "
            "--data points at the right file for this --framework.\n"
            "  - cp_flag is needed for the Table 6 Call/Put split."
        )

    df["cp_flag"] = df["cp_flag"].astype(str).str.strip().str.upper().str[0]
    bad = set(df["cp_flag"].unique()) - {"C", "P"}
    if bad:
        sys.exit(f"ERROR: cp_flag has unexpected values: {bad} (want C/P)")

    # Job 54/55's CNN features are already ONE market-level value per
    # trading day, broadcast identically to every row (call AND put) for
    # that day -- unlike Job 19/20's ae_call_z*/ae_put_z*, no per-row
    # call/put coalescing is needed here.
    n_before = len(df)
    n_missing_cnn = int(df[cnn_cols].isna().any(axis=1).sum())
    # Days without 1,008 days of price history have no CNN features and are dropped.
    df = df.dropna(subset=cnn_cols).reset_index(drop=True)
    print(f"CNN feature check: dropped {n_missing_cnn:,} / {n_before:,} rows "
          f"({n_missing_cnn/n_before*100:.3f}%) with missing CNN feature "
          f"values (days without enough real trailing price history in "
          f"Job 54/55 -- see cnn_deployment_diagnostics.csv / "
          f"cnn_rv_deployment_diagnostics.csv, 'skipped'=True rows)")

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=list(FRAMEWORKS.keys()))
    ap.add_argument("--data", default=None,
                    help="Defaults to the framework's own Job 54/55 output "
                         "file if not given.")
    ap.add_argument("--outdir",
                    default="/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/56")
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--batchnorm", action="store_true")
    ap.add_argument("--hidden", default="128,64,32,16",
                    help="Comma-separated hidden layer widths "
                        "(default matches Week 19 complex architecture).")
    args = ap.parse_args()

    hidden_sizes = tuple(int(x) for x in args.hidden.split(","))
    os.makedirs(args.outdir, exist_ok=True)

    spec = dict(FRAMEWORKS[args.framework])
    feature_cols = spec.pop("feature_cols", None)
    cnn_cols = spec.pop("cnn_cols")
    data_path = args.data or spec.pop("default_data")
    spec.pop("default_data", None)

    print(f"Framework : {args.framework}")
    print(f"Device    : {jc.describe_device()}")
    print(f"Data      : {data_path}")
    print(f"Out dir   : {args.outdir}")
    print(f"Hidden    : {args.hidden}")
    print(f"Dropout   : {args.dropout}")
    print(f"BatchNorm : {args.batchnorm}", flush=True)

    df = load_data(data_path, cnn_cols)
    n_days = df["date"].nunique()
    print(f"Loaded {len(df):,} rows across {n_days:,} trading days", flush=True)
    print(f"Feature columns: {feature_cols}  (in_dim={spec['in_dim']})", flush=True)

    t0 = time.perf_counter()
    # All training and scoring goes through the shared run_framework.
    daily, mean_oos = jc.run_framework(
        df,
        label_col=spec["label_col"],
        fw_name=spec["fw_name"],
        sigma_model_col=spec["sigma_model_col"],
        training_mode=spec["training_mode"],
        out_dir=args.outdir,
        horizon=spec["horizon"],
        in_dim=spec["in_dim"],
        feature_cols=feature_cols,
        dropout_p=args.dropout,
        use_batchnorm=args.batchnorm,
        hidden_sizes=hidden_sizes,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    # ---------- FILE 1: Table 5 Panel D ----------
    mean_ins = float(np.mean([r["insample_rmse_pct"] for r in daily]))
    results_obj = {
        "framework": args.framework,
        "spec": {k: v for k, v in spec.items()},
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
        "mean_outofsample_rmse_pct": mean_oos,  # Table 5 Panel D (5-day oos)
        "daily": daily,
    }
    p1 = jc.save_json(args.outdir, f"results_{args.framework}", results_obj)

    # ---------- FILE 2: Table 6-style Call/Put x bucket ----------
    table6 = jc.aggregate_callput(daily)
    table6_obj = {
        "framework": args.framework,
        "description": (
            "Sample-averaged out-of-sample RMSE (%) by Call/Put x moneyness "
            "bucket (Jiang Table 6 layout), 5-day-ahead horizon."
        ),
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "table6_summary": table6,
        "daily_callput_bucket_rmses": [
            {"date": r["date"], "callput_bucket_rmses": r["callput_bucket_rmses"]}
            for r in daily
        ],
    }
    p2 = jc.save_json(args.outdir, f"table6_{args.framework}", table6_obj)

    print(f"\nDONE in {elapsed_min:.1f} min")
    print(f"  wrote {p1}")
    print(f"  wrote {p2}")
    print(f"\n  mean in-sample  RMSE: {mean_ins:.3f}%")
    print(f"  mean out-sample RMSE: {mean_oos:.3f}%  (Table 5 Panel D)")


if __name__ == "__main__":
    main()
