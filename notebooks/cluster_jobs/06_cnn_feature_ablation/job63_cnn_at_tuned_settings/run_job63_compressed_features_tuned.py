# ============================================================================
# READ FIRST -- Job 63: CNN arms at the tuned settings (Section 8, 'Tuning')
# Changed vs Job 56: the two CNN arms rerun at six (architecture, dropout, epochs) settings chosen
#          from Jobs 58/61/62, where control and placebo already exist, so each setting has all 4 arms.
# Result:  one apparent gain: (128, 64, 32, 16), dropout 0.1, CNN about 0.12-0.15 below the control.
#          Job 64 tests whether it survives other seeds.
# Needs jiang_common.py in the same folder on the cluster (see ../../shared/jiang_common.py).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
run_job63_compressed_features_tuned.py
======================================
Job 63: TREATMENT arms (real Heston compressed CNN features) at the regularization
settings tuned in Jobs 58/61/62. Control (HestonFeature) and placebo
(HestonPlusPlacebo) already exist at these exact (architecture, epochs, dropout)
cells from Jobs 58/61/62, so this job only adds the missing treatment arm:

  cnn   -> HestonPlusCNN   : (moneyness, tau, sigma_heston, cnn_z0..5)      in_dim=9
           features from Job 50's plain CNN (project 54 amer_with_cnn_features.csv)
  cnnrv -> HestonPlusCNNRV : (moneyness, tau, sigma_heston, cnn_rv_z0..5)   in_dim=9
           features from Job 51's CNN+RV  (project 55 amer_with_cnn_rv_features.csv)

Same conventions as Job 56 (label_pure_nn, sigma_model_col=None, direct prediction,
sequential five-day-ahead, rows without CNN features dropped) and the same
n_epochs / arch_tag machinery as Job 62. Seed and training loop are untouched, so
the ONLY difference vs control/placebo at a cell is the 6 extra input columns.

NOTE: days without enough trailing price history have no CNN features and are
dropped (as in Job 56). Compare treatment vs control/placebo on SHARED DATES
(inner join on date), as the notebook cells already do.

OUTPUT (into --outdir): results_<fw_name>_ep<E>_do<D>_h<arch>.json and
table6_<same>.json, e.g. results_HestonPlusCNN_ep50_do0.02_h128-64-32-16.json
(the architecture suffix is ALWAYS written, including for 128-64-32-16).

USAGE
    python run_job63_compressed_features_tuned.py --framework cnn \
        --outdir /path/to/project/63 --hidden 128,64,32,16 --dropout 0.02 --epochs 50
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

import jiang_common as jc

P = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default"
LATENT = 6

FRAMEWORKS = {
    "cnn": dict(
        fw_name="HestonPlusCNN",
        cnn_cols=[f"cnn_z{i}" for i in range(LATENT)],
        default_data=f"{P}/54/amer_with_cnn_features.csv",
    ),
    "cnnrv": dict(
        fw_name="HestonPlusCNNRV",
        cnn_cols=[f"cnn_rv_z{i}" for i in range(LATENT)],
        default_data=f"{P}/55/amer_with_cnn_rv_features.csv",
    ),
}
LABEL_COL, SIGMA_MODEL_COL = "label_pure_nn", None
TRAINING_MODE, HORIZON = "sequential", "five_day_ahead"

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
        sys.exit(f"ERROR: data file is missing required columns: {missing} "
                 f"-- confirm --data points at the right file for this --framework.")
    df["cp_flag"] = df["cp_flag"].astype(str).str.strip().str.upper().str[0]
    bad = set(df["cp_flag"].unique()) - {"C", "P"}
    if bad:
        sys.exit(f"ERROR: cp_flag has unexpected values: {bad} (want C/P)")

    n_before = len(df)
    n_missing = int(df[cnn_cols].isna().any(axis=1).sum())
    # Days without CNN features are dropped; arms are compared on shared dates.
    df = df.dropna(subset=cnn_cols).reset_index(drop=True)
    print(f"CNN feature check: dropped {n_missing:,} / {n_before:,} rows "
          f"({n_missing / n_before * 100:.3f}%) with missing CNN features "
          f"(days without enough trailing price history).")
    # sanity: features must be day-constant (one market-level value per day)
    per_day_std = df.groupby("date")[cnn_cols].std()
    assert (per_day_std.fillna(0) < 1e-9).all().all(), "CNN features are not day-constant"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=list(FRAMEWORKS.keys()))
    ap.add_argument("--data", default=None,
                    help="Defaults to the framework's Job 54/55 CSV.")
    ap.add_argument("--outdir", default=f"{P}/63")
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batchnorm", action="store_true")
    ap.add_argument("--hidden", default="128,64,32,16")
    args = ap.parse_args()

    hidden_sizes = tuple(int(x) for x in args.hidden.split(","))
    os.makedirs(args.outdir, exist_ok=True)
    spec = FRAMEWORKS[args.framework]
    fw_name, cnn_cols = spec["fw_name"], spec["cnn_cols"]
    data_path = args.data or spec["default_data"]
    feature_cols = ["moneyness", "tau", "sigma_heston"] + cnn_cols
    in_dim = len(feature_cols)

    print(f"Framework : {args.framework} ({fw_name}_sequential_five_day_ahead)")
    print(f"Device    : {jc.describe_device()}")
    print(f"Data      : {data_path}")
    print(f"Hidden    : {args.hidden}   Dropout: {args.dropout}   "
          f"Epochs: {args.epochs}   BatchNorm: {args.batchnorm}", flush=True)

    df = load_data(data_path, cnn_cols)
    print(f"Loaded {len(df):,} rows across {df['date'].nunique():,} trading days")
    print(f"Feature columns: {feature_cols}  (in_dim={in_dim})", flush=True)

    t0 = time.perf_counter()
    # KEY: same call as Jobs 58/61/62; only the 6 extra input columns differ from their control/placebo cells.
    daily, mean_oos = jc.run_framework(
        df,
        label_col=LABEL_COL, fw_name=fw_name, sigma_model_col=SIGMA_MODEL_COL,
        training_mode=TRAINING_MODE, out_dir=args.outdir, horizon=HORIZON,
        in_dim=in_dim, feature_cols=feature_cols,
        dropout_p=args.dropout, use_batchnorm=args.batchnorm,
        hidden_sizes=hidden_sizes, n_epochs=args.epochs,
        arch_tag="-".join(str(h) for h in hidden_sizes),
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    out_tag = f"{fw_name}_ep{args.epochs}_do{args.dropout:g}"
    if args.batchnorm:
        out_tag += "_bn"
    out_tag += "_h" + "-".join(str(h) for h in hidden_sizes)

    mean_ins = float(np.mean([r["insample_rmse_pct"] for r in daily]))
    results_obj = {
        "framework": f"{fw_name}_sequential_five_day_ahead",
        "framework_arg": args.framework,
        "spec": dict(label_col=LABEL_COL, fw_name=fw_name,
                     sigma_model_col=SIGMA_MODEL_COL, training_mode=TRAINING_MODE,
                     horizon=HORIZON, in_dim=in_dim),
        "feature_cols": feature_cols,
        "data_path": data_path,
        "regularization": {"hidden_sizes": list(hidden_sizes), "dropout_p": args.dropout,
                           "batchnorm": args.batchnorm, "n_epochs": args.epochs},
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "elapsed_minutes": round(elapsed_min, 1),
        "mean_insample_rmse_pct": mean_ins,
        "mean_outofsample_rmse_pct": mean_oos,
        "daily": daily,
    }
    p1 = jc.save_json(args.outdir, f"results_{out_tag}", results_obj)

    table6 = jc.aggregate_callput(daily)
    table6_obj = {
        "framework": f"{fw_name}_sequential_five_day_ahead",
        "framework_arg": args.framework,
        "description": ("Sample-averaged out-of-sample RMSE (%) by Call/Put x moneyness "
                        f"bucket, 5-day-ahead. n_epochs={args.epochs}, "
                        f"dropout_p={args.dropout}, batchnorm={args.batchnorm}."),
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "table6_summary": table6,
        "daily_callput_bucket_rmses": [
            {"date": r["date"], "callput_bucket_rmses": r["callput_bucket_rmses"]}
            for r in daily
        ],
    }
    p2 = jc.save_json(args.outdir, f"table6_{out_tag}", table6_obj)

    print(f"\nDONE in {elapsed_min:.1f} min\n  wrote {p1}\n  wrote {p2}")
    print(f"\n  mean in-sample  RMSE: {mean_ins:.3f}%")
    print(f"  mean out-sample RMSE: {mean_oos:.3f}%")


if __name__ == "__main__":
    main()
