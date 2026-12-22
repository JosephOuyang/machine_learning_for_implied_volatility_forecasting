# ============================================================================
# READ FIRST -- Job 64: seed replication of Job 63 (Section 8, 'Tuning')
# Changed vs Job 63: all 4 arms rerun with training seeds 43-47 (seed 42 = the original runs), at the
#          two settings that mattered: (128, 64, 32, 16) dropout 0.1, and (16, 8) dropout 0.02.
# Result:  the Job 63 gain did not replicate. The seed-to-seed spread of the CNN-minus-control
#          difference is about 0.30, so a 0.1 effect would need about 70 seeds to detect.
# Needs jiang_common.py in the same folder on the cluster (see ../../shared/jiang_common.py).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
run_job64_seed_replication.py
=============================
Job 64: SEED REPLICATION of the Job 63 comparison. For a chosen set of (architecture,
epochs, dropout) configs, re-run all four arms with different TRAINING seeds so that
treatment-minus-control can be judged against run-to-run noise instead of a single draw:

  control -> HestonFeature          (moneyness, tau, sigma_heston)                 in_dim=3
  placebo -> HestonPlusPlacebo      (+ 6 day-constant N(0,1) noise columns)        in_dim=9
  cnn     -> HestonPlusCNN          (+ cnn_z0..5,    Job 54 features)              in_dim=9
  cnnrv   -> HestonPlusCNNRV        (+ cnn_rv_z0..5, Job 55 features)              in_dim=9

Everything is identical to Jobs 58/61/62/63 (label_pure_nn, sigma_model_col=None, sequential
five-day-ahead, rows without CNN features dropped for the cnn/cnnrv arms) EXCEPT the
training seed, which is passed through jiang_common.run_framework(seed=...). The training seed
controls weight initialisation and per-day mini-batch shuffling. For the placebo arm the SAME
seed value also redraws the noise columns, so each replicate is an independent noise draw.

The original runs used seed 42 (the jiang_common default, files WITHOUT an _s tag), so run
this job with seeds 43..47 and combine with the existing seed-42 files for 6 replicates.

OUTPUT (into --outdir):
  results_<fw_name>_ep<E>_do<D>_h<arch>_s<seed>.json   and  table6_<same>.json
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

import jiang_common as jc

P = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default"
BASE_DATA = "/home/export/calebouy/ondemand/data/amer_with_labels.csv"
LATENT = 6

FRAMEWORKS = {
    "control": dict(fw_name="HestonFeature",    extra_cols=[],                                   default_data=BASE_DATA),
    "placebo": dict(fw_name="HestonPlusPlacebo", extra_cols=[f"rand_z{i}" for i in range(LATENT)], default_data=BASE_DATA),
    "cnn":     dict(fw_name="HestonPlusCNN",    extra_cols=[f"cnn_z{i}" for i in range(LATENT)],    default_data=f"{P}/54/amer_with_cnn_features.csv"),
    "cnnrv":   dict(fw_name="HestonPlusCNNRV",  extra_cols=[f"cnn_rv_z{i}" for i in range(LATENT)], default_data=f"{P}/55/amer_with_cnn_rv_features.csv"),
}
LABEL_COL, SIGMA_MODEL_COL = "label_pure_nn", None
TRAINING_MODE, HORIZON = "sequential", "five_day_ahead"
BASE_FEATURES = ["moneyness", "tau", "sigma_heston"]
REQUIRED = [
    "date", "moneyness", "tau", "sigma_market", "sigma_bs", "sigma_heston",
    "label_bs_nn", "label_heston_nn", "label_pure_nn", "moneyness_bucket", "cp_flag",
]


def load_data(path, fw_key):
    if not os.path.exists(path):
        sys.exit(f"ERROR: data file not found: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])
    need = REQUIRED + (FRAMEWORKS[fw_key]["extra_cols"] if fw_key in ("cnn", "cnnrv") else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {path} is missing required columns: {missing}")
    df["cp_flag"] = df["cp_flag"].astype(str).str.strip().str.upper().str[0]
    bad = set(df["cp_flag"].unique()) - {"C", "P"}
    if bad:
        sys.exit(f"ERROR: cp_flag has unexpected values: {bad} (want C/P)")

    if fw_key in ("cnn", "cnnrv"):
        cols = FRAMEWORKS[fw_key]["extra_cols"]
        n_before = len(df)
        n_missing = int(df[cols].isna().any(axis=1).sum())
        df = df.dropna(subset=cols).reset_index(drop=True)
        print(f"CNN feature check: dropped {n_missing:,} / {n_before:,} rows "
              f"({n_missing / n_before * 100:.3f}%) with missing CNN features.")
        per_day_std = df.groupby("date")[cols].std()
        assert (per_day_std.fillna(0) < 1e-9).all().all(), "CNN features are not day-constant"
    return df


# For the placebo, the seed also redraws the noise, so each replicate is a fresh placebo.
def add_placebo_columns(df, seed):
    """6 day-constant N(0,1) noise columns, one draw per unique trading day (as Job 57)."""
    rng = np.random.default_rng(seed)
    unique_dates = np.sort(df["date"].unique())
    cols = [f"rand_z{i}" for i in range(LATENT)]
    pdf = pd.DataFrame(rng.standard_normal((len(unique_dates), LATENT)), columns=cols)
    pdf.insert(0, "date", unique_dates)
    n0 = df.shape[1]
    df = df.merge(pdf, on="date", how="left")
    assert df.shape[1] == n0 + LATENT and not df[cols].isna().any().any()
    per_day_std = df.groupby("date")[cols].std()
    assert (per_day_std.fillna(0) < 1e-12).all().all(), "placebo features are not day-constant"
    print(f"Generated {LATENT} placebo noise columns, seed={seed}, {len(unique_dates):,} unique days.")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=list(FRAMEWORKS.keys()))
    ap.add_argument("--data", default=None, help="Defaults to the framework's own data file.")
    ap.add_argument("--outdir", default=f"{P}/64")
    ap.add_argument("--hidden", default="128,64,32,16")
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, required=True,
                    help="TRAINING seed (also the noise seed for the placebo arm). Original runs used 42.")
    ap.add_argument("--batchnorm", action="store_true")
    args = ap.parse_args()

    hidden_sizes = tuple(int(x) for x in args.hidden.split(","))
    os.makedirs(args.outdir, exist_ok=True)
    spec = FRAMEWORKS[args.framework]
    fw_name = spec["fw_name"]
    data_path = args.data or spec["default_data"]

    print(f"Framework : {args.framework} ({fw_name}_sequential_five_day_ahead)")
    print(f"Device    : {jc.describe_device()}")
    print(f"Data      : {data_path}")
    print(f"Hidden    : {args.hidden}   Dropout: {args.dropout}   Epochs: {args.epochs}   "
          f"Seed: {args.seed}   BatchNorm: {args.batchnorm}", flush=True)

    df = load_data(data_path, args.framework)
    if args.framework == "placebo":
        df = add_placebo_columns(df, args.seed)
    feature_cols = BASE_FEATURES + spec["extra_cols"]
    in_dim = len(feature_cols)
    print(f"Loaded {len(df):,} rows across {df['date'].nunique():,} trading days")
    print(f"Feature columns: {feature_cols}  (in_dim={in_dim})", flush=True)

    t0 = time.perf_counter()
    daily, mean_oos = jc.run_framework(
        df, label_col=LABEL_COL, fw_name=fw_name, sigma_model_col=SIGMA_MODEL_COL,
        training_mode=TRAINING_MODE, out_dir=args.outdir, horizon=HORIZON,
        in_dim=in_dim, feature_cols=feature_cols,
        dropout_p=args.dropout, use_batchnorm=args.batchnorm,
        hidden_sizes=hidden_sizes, n_epochs=args.epochs,
        arch_tag="-".join(str(h) for h in hidden_sizes),
        # KEY (vs Job 63): the training seed (weight init and mini-batch order) is the only thing that changes.
        seed=args.seed,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    out_tag = f"{fw_name}_ep{args.epochs}_do{args.dropout:g}"
    if args.batchnorm:
        out_tag += "_bn"
    out_tag += "_h" + "-".join(str(h) for h in hidden_sizes) + f"_s{args.seed}"

    mean_ins = float(np.mean([r["insample_rmse_pct"] for r in daily]))
    results_obj = {
        "framework": f"{fw_name}_sequential_five_day_ahead",
        "framework_arg": args.framework,
        "spec": dict(label_col=LABEL_COL, fw_name=fw_name, sigma_model_col=SIGMA_MODEL_COL,
                     training_mode=TRAINING_MODE, horizon=HORIZON, in_dim=in_dim),
        "feature_cols": feature_cols,
        "data_path": data_path,
        "regularization": {"hidden_sizes": list(hidden_sizes), "dropout_p": args.dropout,
                           "batchnorm": args.batchnorm, "n_epochs": args.epochs},
        "seed": args.seed,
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
        "description": ("Sample-averaged out-of-sample RMSE (%) by Call/Put x moneyness bucket, "
                        f"5-day-ahead. n_epochs={args.epochs}, dropout_p={args.dropout}, seed={args.seed}."),
        "device": jc.describe_device(),
        "n_days_recorded": len(daily),
        "table6_summary": table6,
        "daily_callput_bucket_rmses": [
            {"date": r["date"], "callput_bucket_rmses": r["callput_bucket_rmses"]} for r in daily
        ],
    }
    p2 = jc.save_json(args.outdir, f"table6_{out_tag}", table6_obj)

    print(f"\nDONE in {elapsed_min:.1f} min\n  wrote {p1}\n  wrote {p2}")
    print(f"\n  mean in-sample  RMSE: {mean_ins:.3f}%")
    print(f"  mean out-sample RMSE: {mean_oos:.3f}%")


if __name__ == "__main__":
    main()
