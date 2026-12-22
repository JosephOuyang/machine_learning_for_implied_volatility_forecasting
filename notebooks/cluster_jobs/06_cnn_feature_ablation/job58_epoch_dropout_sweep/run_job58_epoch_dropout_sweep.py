#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 58: first tuning sweep of control and placebo (Section 8, 'Tuning')
# Grid:    epochs per day {100, 200, 400, 800} x dropout {0, 0.02, 0.05, 0.1} x {control, placebo},
#          network (128, 64, 32, 16). 32 array tasks.
# Changed vs Jobs 56-57: epochs per day becomes a setting (needs the Job 58 jiang_common, which
#          added n_epochs). Placebo noise is the same draw as Job 57.
# Result:  100-200 epochs beat 800; led to the 50-epoch sweep (Job 61) and the placebo-penalty metric.
# Needs jiang_common.py in the same folder on the cluster (see ../../shared/jiang_common.py).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
run_job58_epoch_dropout_sweep.py
=================================
Job 58: epoch-count x dropout sweep on the CONTROL and PLACEBO frameworks,
per Prof. Schafer's prescribed next step (Week 17/19 meeting) -- simplify
the model / add regularization on the control and placebo FIRST, until
their out-of-sample performance is "comparable," before returning to the
real CNN-feature frameworks (Job 56).

Two frameworks, SAME grid of (n_epochs, dropout_p) combinations applied
to both, so the comparison stays a clean, matched design:

  1. control  -> HestonFeature_sequential_five_day_ahead
       features = (moneyness, tau, sigma_heston), in_dim=3.
       label_col="label_pure_nn", sigma_model_col=None (direct prediction
       of sigma_market, sigma_heston used only as an input feature --
       same convention as Job 56/57, confirmed from run_job_5day_ae.py).

  2. placebo  -> HestonPlusPlacebo_sequential_five_day_ahead
       features = (moneyness, tau, sigma_heston, rand_z0..rand_z5), in_dim=9.
       rand_z0..rand_z5: pure Gaussian noise (mean 0, std 1), ONE draw per
       unique trading day, broadcast identically to every row on that day.
       IDENTICAL generation logic to Job 57 (np.random.default_rng(seed),
       seed=42 by default, day-constant merge + sanity-checked).

Both frameworks read from the SAME base amer_with_labels.csv (sigma_heston
already included) -- the placebo's noise columns are generated here, not
read from a file, exactly as in Job 57.

Reuses this directory's jiang_common.run_framework, which is a Job 58
fork of the Job 56/57 version: identical except for a new optional
`n_epochs` argument (falls back to the module default of 800 when not
given) and a checkpoint/output tag extended with f"_ep{n_epochs}" so
different epoch-count runs at the same dropout value never collide.

USAGE
-----
    python run_job58_epoch_dropout_sweep.py \
        --framework control \
        --data /path/to/amer_with_labels.csv \
        --outdir /path/to/project/58 \
        --hidden 128,64,32,16 --dropout 0.02 --epochs 400

    python run_job58_epoch_dropout_sweep.py \
        --framework placebo \
        --data /path/to/amer_with_labels.csv \
        --outdir /path/to/project/58 \
        --hidden 128,64,32,16 --dropout 0.02 --epochs 400 --seed 42

OUTPUT (per (framework, epochs, dropout) combination, into --outdir), same
two-file convention as Job 56/57, with the epoch count folded into the
filename so every grid cell gets its own pair of files:
  results_<fw_name>_ep<epochs>_do<dropout>.json
  table6_<fw_name>_ep<epochs>_do<dropout>.json
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

import jiang_common as jc


PLACEBO_LATENT_DIM = 6

REQUIRED_COLS = [
    "date", "moneyness", "tau", "sigma_market",
    "sigma_bs", "sigma_heston",
    "label_bs_nn", "label_heston_nn", "label_pure_nn",
    "moneyness_bucket", "cp_flag",
]

FRAMEWORKS = {
    "control": dict(
        fw_name="HestonFeature",
        label_col="label_pure_nn",
        sigma_model_col=None,
        training_mode="sequential",
        horizon="five_day_ahead",
        in_dim=3,
        feature_cols=["moneyness", "tau", "sigma_heston"],
    ),
    "placebo": dict(
        fw_name="HestonPlusPlacebo",
        label_col="label_pure_nn",
        sigma_model_col=None,
        training_mode="sequential",
        horizon="five_day_ahead",
        in_dim=3 + PLACEBO_LATENT_DIM,
        feature_cols=None,  # filled in after the noise columns are generated
    ),
}


def load_base_data(path):
    if not os.path.exists(path):
        sys.exit(f"ERROR: data file not found: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(
            "ERROR: amer_with_labels.csv is missing required columns: "
            f"{missing}\n"
            "  - sigma_heston is needed for both the control and placebo "
            "input features.\n"
            "  - cp_flag is needed for the Table 6 Call/Put split.\n"
            "  - moneyness_bucket is needed for ITM/ATM/OTM."
        )

    df["cp_flag"] = df["cp_flag"].astype(str).str.strip().str.upper().str[0]
    bad = set(df["cp_flag"].unique()) - {"C", "P"}
    if bad:
        sys.exit(f"ERROR: cp_flag has unexpected values: {bad} (want C/P)")

    return df


# Placebo columns generated exactly as in Job 57 (same seed, same draw).
def add_placebo_columns(df, seed):
    """
    Generate the 6 placebo (pure noise) columns EXACTLY as Job 57 did: one
    draw per unique trading day, broadcast identically to every row on
    that day, confirmed day-constant.
    """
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

    per_day_std = df.groupby("date")[rand_cols].std()
    assert (per_day_std.fillna(0) < 1e-12).all().all(), (
        "placebo features are not day-constant -- broadcast failed")

    print(f"Generated {PLACEBO_LATENT_DIM} placebo (pure noise) columns, "
          f"seed={seed}, one draw per of {len(unique_dates):,} unique "
          f"trading days, confirmed day-constant across all rows.")

    return df, rand_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=list(FRAMEWORKS.keys()),
                     help="'control' = HestonFeature (moneyness, tau, "
                          "sigma_heston). 'placebo' = HestonPlusPlacebo "
                          "(+ 6 day-constant noise columns).")
    ap.add_argument("--data", required=True,
                     help="Path to the BASE amer_with_labels.csv (same file "
                          "for both frameworks -- no CNN-augmented file "
                          "needed here).")
    ap.add_argument("--outdir",
                     default="/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/58")
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=800,
                     help="Per-day epoch count (Job 58's new sweep axis). "
                          "Default 800 matches Job 56/57's unmodified "
                          "jiang_common.N_EPOCHS.")
    ap.add_argument("--batchnorm", action="store_true")
    ap.add_argument("--hidden", default="128,64,32,16",
                     help="Comma-separated hidden layer widths "
                          "(default matches Job 56/57's complex architecture).")
    ap.add_argument("--seed", type=int, default=42,
                     help="Seed for the placebo noise draw (ignored for "
                          "--framework control). NOT the training seed, "
                          "which is jiang_common.SEED and is unaffected.")
    args = ap.parse_args()

    hidden_sizes = tuple(int(x) for x in args.hidden.split(","))
    os.makedirs(args.outdir, exist_ok=True)

    spec = dict(FRAMEWORKS[args.framework])
    fw_name = spec["fw_name"]

    print(f"Framework  : {args.framework} ({fw_name}_sequential_five_day_ahead)")
    print(f"Device     : {jc.describe_device()}")
    print(f"Data       : {args.data}")
    print(f"Out dir    : {args.outdir}")
    print(f"Hidden     : {args.hidden}")
    print(f"Dropout    : {args.dropout}")
    print(f"BatchNorm  : {args.batchnorm}")
    print(f"Epochs     : {args.epochs}  (Job 58 sweep axis; jiang_common "
          f"default is {jc.N_EPOCHS})")
    if args.framework == "placebo":
        print(f"Noise seed : {args.seed}")
    print(flush=True)

    df = load_base_data(args.data)

    if args.framework == "placebo":
        df, rand_cols = add_placebo_columns(df, args.seed)
        feature_cols = ["moneyness", "tau", "sigma_heston"] + rand_cols
    else:
        rand_cols = []
        feature_cols = spec["feature_cols"]

    in_dim = len(feature_cols)
    n_days = df["date"].nunique()
    print(f"Loaded {len(df):,} rows across {n_days:,} trading days", flush=True)
    print(f"Feature columns: {feature_cols}  (in_dim={in_dim})", flush=True)

    t0 = time.perf_counter()
    daily, mean_oos = jc.run_framework(
        df,
        label_col=spec["label_col"],
        fw_name=fw_name,
        sigma_model_col=spec["sigma_model_col"],
        training_mode=spec["training_mode"],
        out_dir=args.outdir,
        horizon=spec["horizon"],
        in_dim=in_dim,
        feature_cols=feature_cols,
        dropout_p=args.dropout,
        use_batchnorm=args.batchnorm,
        hidden_sizes=hidden_sizes,
        # KEY (vs Jobs 56-57): epochs per day set per array task.
        n_epochs=args.epochs,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    # Grid-cell-unique output name: fw_name + epochs + dropout (+ bn if on).
    out_tag = f"{fw_name}_ep{args.epochs}_do{args.dropout:g}"
    if args.batchnorm:
        out_tag += "_bn"

    # ---------- FILE 1: Table 5 Panel D ----------
    mean_ins = float(np.mean([r["insample_rmse_pct"] for r in daily]))
    results_obj = {
        "framework": f"{fw_name}_sequential_five_day_ahead",
        "framework_arg": args.framework,
        "spec": {
            "label_col": spec["label_col"], "fw_name": fw_name,
            "sigma_model_col": spec["sigma_model_col"],
            "training_mode": spec["training_mode"],
            "horizon": spec["horizon"], "in_dim": in_dim,
            **({"placebo_noise_seed": args.seed} if args.framework == "placebo" else {}),
        },
        "feature_cols": feature_cols,
        "regularization": {
            "hidden_sizes": list(hidden_sizes),
            "dropout_p": args.dropout,
            "batchnorm": args.batchnorm,
            "n_epochs": args.epochs,
        },
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "elapsed_minutes": round(elapsed_min, 1),
        "mean_insample_rmse_pct": mean_ins,
        "mean_outofsample_rmse_pct": mean_oos,
        "daily": daily,
    }
    p1 = jc.save_json(args.outdir, f"results_{out_tag}", results_obj)

    # ---------- FILE 2: Table 6-style Call/Put x bucket ----------
    table6 = jc.aggregate_callput(daily)
    table6_obj = {
        "framework": f"{fw_name}_sequential_five_day_ahead",
        "framework_arg": args.framework,
        "description": (
            "Sample-averaged out-of-sample RMSE (%) by Call/Put x moneyness "
            "bucket (Jiang Table 6 layout), 5-day-ahead horizon. "
            f"n_epochs={args.epochs}, dropout_p={args.dropout}, "
            f"batchnorm={args.batchnorm}."
        ),
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "table6_summary": table6,
        "daily_callput_bucket_rmses": [
            {"date": r["date"], "callput_bucket_rmses": r["callput_bucket_rmses"]}
            for r in daily
        ],
    }
    p2 = jc.save_json(args.outdir, f"table6_{out_tag}", table6_obj)

    print(f"\nDONE in {elapsed_min:.1f} min")
    print(f"  wrote {p1}")
    print(f"  wrote {p2}")
    print(f"\n  mean in-sample  RMSE: {mean_ins:.3f}%")
    print(f"  mean out-sample RMSE: {mean_oos:.3f}%  (Table 5 Panel D)")


if __name__ == "__main__":
    main()
