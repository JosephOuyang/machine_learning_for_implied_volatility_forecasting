# ============================================================================
# READ FIRST -- Job 66: zero-weight add-on test, round 1 (overview Section 8)
# Step 1 (--framework control): rerun the control (HestonFeature, sequential, five days ahead,
#         50 epochs per day) and SAVE its weights after every day t.
# Step 2 (placebo / cnn / cnnrv): for each day t separately, start from the control's day-t weights,
#         add 6 new input columns at weight 0, train 100 more epochs, and record IS and OOS every 25.
# Extra training here is the same as the control's: mini-batches of 32, dropout on, lr 1e-3.
# Result:  every arm got WORSE than the control, in-sample too: training noise pushed the new
#         weights away from zero. Job 67 repeats this with stable extra training.
# Needs jiang_common.py in the same folder on the cluster (the Job 64 version = ../../shared/jiang_common.py).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
run_job66_warmstart.py
======================
Job 66: WARM-START experiment (the professor's proposal, per trading day).

Step 1  --framework control
    Re-runs the usual control (HestonFeature, sequential, five-day-ahead, 50 epochs/day, same as Jobs 58-64)
    and SAVES, for every trading day t, the network + Adam state it ends with after training on day t
    (the exact weights its in-sample / out-of-sample RMSEs are measured with).
        <outdir>/ctrl_weights_h<arch>_do<p>_ep<E>_s<seed>/w_<date>.pt

Step 2  --framework placebo | cnn | cnnrv      (run AFTER step 1 has finished)
    For every trading day t:
      1. build the wider network (3 + 6 inputs);
      2. copy the control's day-t final weights into it; the first-layer weights of the 6 new
         input columns are set to EXACTLY 0 (Adam moments for them are 0 too);
      3. check that, before any training, it reproduces the control's predictions (max |diff| < 1e-5);
      4. train it for --extra-epochs MORE epochs on day t's data;
      5. record in-sample / out-of-sample RMSE at epoch 0 (== control) and every --eval-every
         extra epochs, up to the last one (the reported number).
    Each day starts from the control's day-t weights independently (no chaining of the treatment's own
    weights from one day to the next), so every day is a paired "control fit vs control fit + new features".
    Zero weights on the new columns mean it starts exactly where the control ended; it only moves
    away if the extra columns lower the training loss.

OUTPUT (--outdir):
  control : results_<fw>_ep<E>_do<p>_h<arch>_s<seed>.json
  others  : results_<fw>_warm_ep<E>+<X>_do<p>_h<arch>_s<seed>.json
            daily[i] has insample_rmse_pct / outofsample_rmse_pct (after all extra epochs, same field names as
            earlier jobs, so the existing plotting cells can read them), *_ep0 (start == control), and "curve".
"""

import os
import sys
import json
import copy
import time
import argparse

import numpy as np
import pandas as pd
import torch

import jiang_common as jc

P = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default"
BASE_DATA = "/home/export/calebouy/ondemand/data/amer_with_labels.csv"
LATENT = 6
BASE_FEATURES = ["moneyness", "tau", "sigma_heston"]
LABEL_COL = "label_pure_nn"
HORIZON_SHIFT = 5                                   # five-day-ahead
FRAMEWORKS = {
    "control": dict(fw_name="HestonFeature",     extra_cols=[],                                      default_data=BASE_DATA),
    "placebo": dict(fw_name="HestonPlusPlacebo", extra_cols=[f"rand_z{i}" for i in range(LATENT)],    default_data=BASE_DATA),
    "cnn":     dict(fw_name="HestonPlusCNN",     extra_cols=[f"cnn_z{i}" for i in range(LATENT)],     default_data=f"{P}/54/amer_with_cnn_features.csv"),
    "cnnrv":   dict(fw_name="HestonPlusCNNRV",   extra_cols=[f"cnn_rv_z{i}" for i in range(LATENT)],  default_data=f"{P}/55/amer_with_cnn_rv_features.csv"),
}
REQUIRED = ["date", "moneyness", "tau", "sigma_market", "sigma_heston", "label_pure_nn", "cp_flag"]
DEVICE = jc.DEVICE


# --------------------------------------------------------------------------- data (same as Job 64)
def load_data(path, fw_key):
    if not os.path.exists(path):
        sys.exit(f"ERROR: data file not found: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df["date"] = pd.to_datetime(df["date"])
    need = REQUIRED + (FRAMEWORKS[fw_key]["extra_cols"] if fw_key in ("cnn", "cnnrv") else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {path} is missing required columns: {missing}")
    if fw_key in ("cnn", "cnnrv"):
        cols = FRAMEWORKS[fw_key]["extra_cols"]
        n_before = len(df)
        n_missing = int(df[cols].isna().any(axis=1).sum())
        df = df.dropna(subset=cols).reset_index(drop=True)
        print(f"CNN feature check: dropped {n_missing:,} / {n_before:,} rows with missing CNN features.")
    return df


def add_placebo_columns(df, seed):
    """6 day-constant N(0,1) noise columns, one draw per unique trading day (as Jobs 57 / 64)."""
    rng = np.random.default_rng(seed)
    unique_dates = np.sort(df["date"].unique())
    cols = [f"rand_z{i}" for i in range(LATENT)]
    pdf = pd.DataFrame(rng.standard_normal((len(unique_dates), LATENT)), columns=cols)
    pdf.insert(0, "date", unique_dates)
    df = df.merge(pdf, on="date", how="left")
    print(f"Generated {LATENT} placebo noise columns, seed={seed}, {len(unique_dates):,} unique days.")
    return df


def day_split(df, dates, idx):
    """Train = day t, test = day t+5 (or None). Mirrors jiang_common.run_framework('five_day_ahead')."""
    train_df = df[df["date"] == dates[idx]]
    test_df = df[df["date"] == dates[idx + HORIZON_SHIFT]] if idx + HORIZON_SHIFT < len(dates) else None
    have_test = test_df is not None and len(test_df) >= 5
    return train_df, test_df, have_test


def rmses(model, train_df, test_df, have_test, X_train, X_test):
    ins = jc.compute_rmse_pct(train_df["sigma_market"].values, jc.predict(model, X_train))
    oos = jc.compute_rmse_pct(test_df["sigma_market"].values, jc.predict(model, X_test)) if have_test else None
    return ins, oos


def arch_tag(hidden):
    return "-".join(str(h) for h in hidden)


def wdir_path(outdir, hidden, dropout, epochs, seed):
    return os.path.join(outdir, f"ctrl_weights_h{arch_tag(hidden)}_do{dropout:g}_ep{epochs}_s{seed}")


def wfile(wdir, date):
    return os.path.join(wdir, f"w_{pd.Timestamp(date).date()}.pt")


# --------------------------------------------------------------------------- STEP 1: control + save weights
# Step 1: the control's sequential chain, saving each day's weights and optimizer state.
def run_control(df, args, hidden):
    wdir = wdir_path(args.outdir, hidden, args.dropout, args.epochs, args.seed)
    os.makedirs(wdir, exist_ok=True)
    dates = sorted(df["date"].unique())
    in_dim = len(BASE_FEATURES)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = jc.JiangNN(in_dim=in_dim, hidden_sizes=hidden, dropout_p=args.dropout, use_batchnorm=False).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=jc.LR, eps=jc.ADAM_EPS)

    results, start = [], 0
    done = [i for i in range(len(dates)) if os.path.exists(wfile(wdir, dates[i]))]
    if done:                                                          # resume from the latest saved day
        for i in done:
            results.append(torch.load(wfile(wdir, dates[i]), map_location=DEVICE, weights_only=False)["result"])
        ck = torch.load(wfile(wdir, dates[done[-1]]), map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = done[-1] + 1
        print(f"Resumed control from date index {start}", flush=True)

    t0 = time.perf_counter()
    for idx in range(start, len(dates)):
        train_df, test_df, have_test = day_split(df, dates, idx)
        if len(train_df) < 5:
            continue
        X_train, y_train = jc.to_tensors(train_df, BASE_FEATURES, LABEL_COL)
        X_test = jc.to_tensors(test_df, BASE_FEATURES, LABEL_COL)[0] if have_test else None
        torch.manual_seed(args.seed + idx); np.random.seed(args.seed + idx)      # same per-day reseed as jiang_common
        for _ in range(args.epochs):
            jc.train_one_epoch(model, X_train, y_train, opt)
        ins, oos = rmses(model, train_df, test_df, have_test, X_train, X_test)
        res = {"date": str(pd.Timestamp(dates[idx]).date()), "insample_rmse_pct": ins, "outofsample_rmse_pct": oos,
               "n_train": int(len(train_df)), "n_test": int(len(test_df)) if have_test else 0}
        results.append(res)
        # Saved per day: w_<date>.pt in ctrl_weights_<config>/ (read by Jobs 66-70).
        torch.save({"idx": idx, "model": model.state_dict(), "opt": opt.state_dict(), "result": res}, wfile(wdir, dates[idx]))
        if (idx + 1) % 25 == 0 or idx == len(dates) - 1:
            oo = [r["outofsample_rmse_pct"] for r in results if r["outofsample_rmse_pct"] is not None]
            print(f"  [{idx + 1:4d}/{len(dates)}] {res['date']}  in={ins:.3f}%  oos={oos if oos is None else round(oos, 3)}  "
                  f"avg_oos={np.mean(oo):.3f}%  ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    return results, wdir


# --------------------------------------------------------------------------- STEP 2: warm-started arm
# KEY: build the wider network, copy the control's day-t weights in, and set the new input columns' first-layer weights to exactly 0.
def warm_start(ctrl_ck, hidden, dropout, in_dim_new, k_old):
    """New wider model + Adam holding the control's weights; first-layer columns k_old.. are exactly zero."""
    model = jc.JiangNN(in_dim=in_dim_new, hidden_sizes=hidden, dropout_p=dropout, use_batchnorm=False).to(DEVICE)
    sd, csd = model.state_dict(), ctrl_ck["model"]
    for key in sd:
        if key == "network.0.weight":                                  # first Linear: [out, in]
            assert csd[key].shape[1] == k_old, f"control first layer has {csd[key].shape[1]} inputs, expected {k_old}"
            sd[key].zero_(); sd[key][:, :k_old] = csd[key]
        else:
            sd[key] = csd[key].clone()
    model.load_state_dict(sd)

    opt = torch.optim.Adam(model.parameters(), lr=jc.LR, eps=jc.ADAM_EPS)
    osd = copy.deepcopy(ctrl_ck["opt"])
    for name in ("exp_avg", "exp_avg_sq"):                             # param index 0 == first-layer weight
        old = osd["state"][0][name]
        new = torch.zeros(old.shape[0], in_dim_new, dtype=old.dtype, device=old.device)
        # Optimizer (Adam) state for the new columns also starts at zero.
        new[:, :k_old] = old
        osd["state"][0][name] = new
    opt.load_state_dict(osd)
    return model, opt


def run_arm(df, args, hidden, feature_cols, wdir):
    dates = sorted(df["date"].unique())
    k_old, in_dim = len(BASE_FEATURES), len(feature_cols)
    snaps = sorted(set(range(args.eval_every, args.extra_epochs + 1, args.eval_every)) | {args.extra_epochs})
    part = os.path.join(args.outdir, f"partial_{args.framework}_h{arch_tag(hidden)}_do{args.dropout:g}_x{args.extra_epochs}_s{args.seed}.jsonl")
    results = []
    if os.path.exists(part):
        with open(part) as f:
            results = [json.loads(l) for l in f if l.strip()]
        print(f"Resumed {len(results)} finished days from {part}", flush=True)
    finished = {r["date"] for r in results}

    t0, n_skip = time.perf_counter(), 0
    for idx in range(len(dates)):
        dstr = str(pd.Timestamp(dates[idx]).date())
        if dstr in finished:
            continue
        train_df, test_df, have_test = day_split(df, dates, idx)
        if len(train_df) < 5 or not os.path.exists(wfile(wdir, dates[idx])):
            n_skip += 1
            continue
        ck = torch.load(wfile(wdir, dates[idx]), map_location=DEVICE, weights_only=False)
        model, opt = warm_start(ck, hidden, args.dropout, in_dim, k_old)

        X_train, y_train = jc.to_tensors(train_df, feature_cols, LABEL_COL)
        X_test = jc.to_tensors(test_df, feature_cols, LABEL_COL)[0] if have_test else None

        # epoch-0 check: must reproduce the control's predictions exactly (new columns have zero weight)
        ctrl_model = jc.JiangNN(in_dim=k_old, hidden_sizes=hidden, dropout_p=args.dropout, use_batchnorm=False).to(DEVICE)
        ctrl_model.load_state_dict(ck["model"])
        d_tr = np.abs(jc.predict(model, X_train) - jc.predict(ctrl_model, X_train[:, :k_old])).max()
        d_te = np.abs(jc.predict(model, X_test) - jc.predict(ctrl_model, X_test[:, :k_old])).max() if have_test else 0.0
        maxdiff = float(max(d_tr, d_te))
        # Check on every day: before extra training, the arm reproduces the control's predictions exactly.
        assert maxdiff < 1e-5, f"{dstr}: epoch-0 predictions differ from the control by {maxdiff:.2e}"

        ins0, oos0 = rmses(model, train_df, test_df, have_test, X_train, X_test)
        curve, done = {"0": {"is": ins0, "oos": oos0}}, 0
        torch.manual_seed(args.seed + idx + 10_000); np.random.seed(args.seed + idx + 10_000)
        # Extra training (mini-batch, dropout on) with IS/OOS recorded at each checkpoint (+25, +50, ...).
        for target in snaps:
            for _ in range(target - done):
                jc.train_one_epoch(model, X_train, y_train, opt)
            done = target
            i_, o_ = rmses(model, train_df, test_df, have_test, X_train, X_test)
            curve[str(target)] = {"is": i_, "oos": o_}
        res = {"date": dstr,
               "insample_rmse_pct": curve[str(args.extra_epochs)]["is"], "outofsample_rmse_pct": curve[str(args.extra_epochs)]["oos"],
               "insample_rmse_pct_ep0": ins0, "outofsample_rmse_pct_ep0": oos0, "epoch0_maxdiff": maxdiff,
               "curve": curve, "n_train": int(len(train_df)), "n_test": int(len(test_df)) if have_test else 0}
        results.append(res)
        with open(part, "a") as f:
            f.write(json.dumps(res) + "\n")
        if len(results) % 25 == 0:
            oo = [r["outofsample_rmse_pct"] for r in results if r["outofsample_rmse_pct"] is not None]
            o0 = [r["outofsample_rmse_pct_ep0"] for r in results if r["outofsample_rmse_pct_ep0"] is not None]
            print(f"  [{len(results):4d} days] {dstr}  in {ins0:.3f}->{res['insample_rmse_pct']:.3f}   "
                  f"avg oos {np.mean(o0):.3f} (start) -> {np.mean(oo):.3f} (end)   ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    if n_skip:
        print(f"  ({n_skip} days skipped: too few rows or no saved control weights)")
    results.sort(key=lambda r: r["date"])
    return results


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=list(FRAMEWORKS))
    ap.add_argument("--data", default=None)
    ap.add_argument("--outdir", default=f"{P}/66")
    ap.add_argument("--hidden", default="128,64,32,16")
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=50, help="the control's epochs per day (kept at 50)")
    ap.add_argument("--extra-epochs", dest="extra_epochs", type=int, default=100,
                    help="additional epochs for the warm-started arms (total = epochs + extra)")
    ap.add_argument("--eval-every", dest="eval_every", type=int, default=25,
                    help="record IS/OOS every this many extra epochs (the curve); the last one is the reported value")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    hidden = tuple(int(x) for x in args.hidden.split(","))
    os.makedirs(args.outdir, exist_ok=True)
    spec = FRAMEWORKS[args.framework]
    fw_name = spec["fw_name"]
    data_path = args.data or spec["default_data"]
    print(f"Framework {args.framework} ({fw_name})  hidden={hidden}  dropout={args.dropout}  control epochs={args.epochs}  "
          f"extra={args.extra_epochs}  seed={args.seed}  device={jc.describe_device()}\nData: {data_path}", flush=True)

    df = load_data(data_path, args.framework)
    if args.framework == "placebo":
        df = add_placebo_columns(df, args.seed)
    feature_cols = BASE_FEATURES + spec["extra_cols"]
    print(f"{len(df):,} rows, {df['date'].nunique():,} days, features={feature_cols}", flush=True)

    t0 = time.perf_counter()
    if args.framework == "control":
        daily, wdir = run_control(df, args, hidden)
        out_name = f"results_{fw_name}_ep{args.epochs}_do{args.dropout:g}_h{arch_tag(hidden)}_s{args.seed}"
        print(f"saved per-day control weights in {wdir}")
    else:
        wdir = wdir_path(args.outdir, hidden, args.dropout, args.epochs, args.seed)
        if not os.path.isdir(wdir):
            sys.exit(f"ERROR: control weights not found: {wdir}\nRun --framework control with the same --outdir/--hidden/--dropout/--epochs/--seed first.")
        daily = run_arm(df, args, hidden, feature_cols, wdir)
        out_name = f"results_{fw_name}_warm_ep{args.epochs}+{args.extra_epochs}_do{args.dropout:g}_h{arch_tag(hidden)}_s{args.seed}"

    ins = [r["insample_rmse_pct"] for r in daily if r["insample_rmse_pct"] is not None]
    oos = [r["outofsample_rmse_pct"] for r in daily if r["outofsample_rmse_pct"] is not None]
    obj = {"framework": f"{fw_name}_sequential_five_day_ahead", "framework_arg": args.framework, "feature_cols": feature_cols,
           "data_path": data_path, "seed": args.seed,
           "regularization": {"hidden_sizes": list(hidden), "dropout_p": args.dropout, "n_epochs": args.epochs,
                              "extra_epochs": 0 if args.framework == "control" else args.extra_epochs},
           "n_days_recorded": len(daily), "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 1),
           "mean_insample_rmse_pct": float(np.mean(ins)), "mean_outofsample_rmse_pct": float(np.mean(oos)), "daily": daily}
    path = jc.save_json(args.outdir, out_name, obj)
    print(f"\nDONE  wrote {path}\n  mean in-sample  RMSE: {np.mean(ins):.3f}%\n  mean out-sample RMSE: {np.mean(oos):.3f}%")
    if args.framework != "control":
        for e in ["0"] + sorted({k for r in daily for k in r["curve"] if k != "0"}, key=int):
            iv = [r["curve"][e]["is"] for r in daily if e in r["curve"]]
            ov = [r["curve"][e]["oos"] for r in daily if e in r["curve"] and r["curve"][e]["oos"] is not None]
            print(f"  after {e:>4s} extra epochs: IS {np.mean(iv):.3f}   OOS {np.mean(ov):.3f}")


if __name__ == "__main__":
    main()
