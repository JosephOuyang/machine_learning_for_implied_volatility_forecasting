# ============================================================================
# READ FIRST -- jiang_common.py: the shared library behind every forecasting job
# What it holds: the network (JiangNN), one epoch of training, RMSE helpers, and run_framework(),
# which runs one framework over all ~1,926 trading days and writes results_*.json / table6_*.json.
#
# How a run works (run_framework): for each trading day t, train on day t's options, record
# in-sample RMSE on day t, and out-of-sample RMSE on the horizon's test day (same day: 30% held
# out; one day ahead: day t+1; five days ahead: day t+5). 'Sequential' keeps one network from day
# to day; 'independent' starts a fresh one each day.
#
# Version history (each job folder on the cluster carried its own copy):
#   Weeks 15-17  original: fixed (32, 16, 8) network = Jiang Table 3
#   Week 18      hidden sizes, dropout, batch-norm options      (used by Jobs 56-57)
#   Job 58       n_epochs option (epochs per day)
#   Jobs 62-63   arch_tag (architecture in output file names)
#   Job 64       seed option                                    <- THIS COPY, used unchanged by Jobs 64-70
# Each addition defaults to the old behaviour, so earlier calls reproduce earlier results.
# The notes below were written as each version was made. Code unchanged; only # comments added.
# ============================================================================
"""
jiang_common.py
===============
Job 64 fork (Job 63 + optional training `seed`) of (Job 58 fork + optional arch_tag) of the Week 18 dropout/batch-norm jiang_common.py (the file
used by Job 56 and Job 57, hidden_sizes/dropout_p/use_batchnorm already
present, default architecture (32,16,8) = paper Table 3).

WHAT CHANGED VS. THE JOB 56/57 VERSION
---------------------------------------
Job 58 sweeps EPOCH COUNT in addition to dropout. The only behavioural
change here is a new optional `n_epochs` argument on run_framework():

  - n_epochs=None (default)  -> falls back to the module constant
    N_EPOCHS (800, unchanged), so calling run_framework() exactly as
    Job 56/57 did reproduces their behaviour bit-for-bit.
  - n_epochs=<int>           -> overrides N_EPOCHS for this call only,
    training each day for that many epochs instead of 800.

The checkpoint/output tag is extended to encode n_epochs whenever it is
explicitly passed (f"_ep{n_epochs}"), so different epoch-count runs at
the SAME dropout value get distinct checkpoint files and never clobber
or silently resume from each other. (The tag already encoded dropout_p
and use_batchnorm; epoch count was the one axis Job 56/57 never swept,
so it was never added to the tag before now.)

Everything else -- JiangNN, train_one_epoch, the day-by-day sequential/
independent loop, resume logic, Table 4/5/6 outputs -- is UNCHANGED
from the Job 56/57 version.

Original description (Job 56/57 file)
--------------------------------------
Shared functions for Week 15 (Jiang et al. 2026 replication) and
Week 16 (HestonFeature extension) on CMU's Wright cluster.

This module contains everything the per-framework driver needs:
  - the JiangNN architecture (hidden sizes configurable; default 32->16->8->1,
    ReLU, Xavier Normal matches Table 3)
  - training / prediction / RMSE utilities
  - the run_framework() loop that trains and tests one framework

WHAT CHANGED VS. THE COLAB NOTEBOOK
-----------------------------------
1. Calibration is NOT here. amer_with_labels.csv already contains
   sigma_bs, sigma_heston, the three label columns, moneyness_bucket,
   and cp_flag (built in Colab Cells 15.1-15.4). We only train + test.

2. Device-aware. Picks CUDA on Wright's L40 if available, else CPU.

3. run_framework() now returns BOTH:
      (a) the Table 4/5-style daily results (in-sample + out-of-sample
          RMSE, plus ITM/ATM/OTM bucket RMSEs), AND
      (b) Table 6-style per-day RMSE split by Call/Put x ITM/ATM/OTM.
   The driver writes these to two separate JSON files.

4. In-sample is now decoupled from the test horizon. For one_day_ahead and
   five_day_ahead the in-sample fit depends ONLY on day t, so it is trained
   and recorded on EVERY trading day with >= 5 options, regardless of whether
   a valid test day (t+1 / t+5) exists. Out-of-sample is computed only when a
   test day exists, and is None otherwise (the last 1 day for one_day_ahead,
   the last 5 days for five_day_ahead). Combined with per-day reseeding
   (torch.manual_seed(SEED + idx)) and a fixed seed before the persistent
   sequential model is built, this makes the 1-day and 5-day in-sample RMSE
   columns identical, as Jiang footnote 2 implies they must be (both horizons
   share the same day-t in-sample training).

RMSE units: RMSE * 100, percentage points of IV. Matches Jiang
Tables 4, 5, 6 "RMSE (in %)".
"""

import os
import json
import time
import datetime
import subprocess
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# =============================================================================
# DETERMINISM + DEVICE
# =============================================================================

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device():
    if DEVICE.type == "cuda":
        name = torch.cuda.get_device_name(0)
        return f"CUDA ({name})"
    return "CPU"


# =============================================================================
# HYPERPARAMETERS
# Set to the paper's Table 3 values (800 epochs, batch size 32).
# N_EPOCHS is the DEFAULT epoch count; Job 58 overrides it per-call via
# run_framework(..., n_epochs=...) without touching this module constant,
# so any caller that omits n_epochs still gets the paper's 800.
# =============================================================================

FEATURE_COLS = ["moneyness", "tau"]
FEATURE_COLS_HESTON = ["moneyness", "tau", "sigma_heston"]

# Paper settings (Jiang Table 3). Jobs from 58 on override epochs per call (often 50).
N_EPOCHS = 800          # Jiang et al. (2026) Table 3 -- default, see run_framework(n_epochs=...)
BATCH_SIZE = 32         # Jiang et al. (2026) Table 3
LR = 1e-3
ADAM_EPS = 1e-7

# -----------------------------------------------------------------------------
# REGULARIZATION (Week 18: dropout / batch-norm experiment; Job 58: + epochs)
# -----------------------------------------------------------------------------
# These are OFF by default so the baseline reproduces the paper's Table 3
# architecture EXACTLY (32 -> 16 -> 8 -> 1, ReLU, no regularization). The driver
# turns them on per-run via JiangNN(..., dropout_p=..., use_batchnorm=...).
#
# Why: the Week 17 meeting flagged that the 5-day-ahead frameworks overfit
# (in-sample RMSE shrinks while out-of-sample RMSE grows, and the 5-day OOS is
# worse than the model-boosted Heston framework). Prof. Schafer's prescription
# was to (a) simplify the architecture / reduce epochs and, in parallel,
# (b) add dropout as a regularizer to smooth the fitted IV surface and improve
# OOS generalization, on BOTH the control and placebo frameworks first, until
# their OOS performance is comparable -- Job 58's purpose. Batch-norm is
# included as a second, optional smoothing knob. Hidden layer widths are
# configurable via hidden_sizes (default (32, 16, 8) = paper Table 3).
DROPOUT_P = 0.0         # 0.0 = no dropout (paper default); try 0.1-0.3
USE_BATCHNORM = False   # False = no batch-norm (paper default)


# =============================================================================
# NEURAL NETWORK  (Jiang et al. 2026 Table 3, with configurable hidden sizes)
# Default: 32 -> 16 -> 8 -> 1, ReLU, Adam, Xavier Normal init.
# Wide variant (Job 56/57/58): 128 -> 64 -> 32 -> 16 -> 1.
# in_dim=2: (moneyness, tau).  in_dim=3: + sigma_heston (Week 16 extension).
# =============================================================================

# The forecasting network: an MLP. hidden_sizes default (32, 16, 8); the later control uses (128, 64, 32, 16).
class JiangNN(nn.Module):
    """
    MLP with configurable hidden layer widths, ReLU activations, Xavier Normal
    init.  Default hidden_sizes=(32, 16, 8) reproduces the Jiang et al. (2026)
    Table 3 architecture (32 -> 16 -> 8 -> 1) exactly.  Pass
    hidden_sizes=(128, 64, 32, 16) for the wide 4-layer variant.

    Regularization (Week 18, OFF by default so the baseline == the paper):
      dropout_p > 0    : inserts nn.Dropout(dropout_p) AFTER each hidden ReLU
                         (not on the final linear output). At eval() time
                         dropout is a no-op, so test-time predictions are
                         deterministic.
      use_batchnorm    : inserts nn.BatchNorm1d AFTER each hidden Linear and
                         BEFORE its ReLU (the standard Linear->BN->ReLU order).

    count_params() reports the total parameter count for the current
    hidden_sizes (dropout adds zero parameters; batch-norm adds
    2 * sum(hidden_sizes) affine params).
    """

    def __init__(self, in_dim: int = 2, hidden_sizes=(32, 16, 8),
                 dropout_p: float = None, use_batchnorm: bool = None):
        super().__init__()
        # Fall back to module-level defaults (paper config) when unspecified.
        if dropout_p is None:
            dropout_p = DROPOUT_P
        if use_batchnorm is None:
            use_batchnorm = USE_BATCHNORM
        self.dropout_p = float(dropout_p)
        self.use_batchnorm = bool(use_batchnorm)

        widths = [in_dim] + list(hidden_sizes)
        layers = []
        for i in range(len(widths) - 1):
            layers.append(nn.Linear(widths[i], widths[i + 1]))
            if self.use_batchnorm:
                layers.append(nn.BatchNorm1d(widths[i + 1]))
            layers.append(nn.ReLU())
            if self.dropout_p > 0.0:
                layers.append(nn.Dropout(self.dropout_p))
        layers.append(nn.Linear(hidden_sizes[-1], 1))  # output head: no BN, no dropout
        self.network = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # BatchNorm1d needs >1 row in train mode; per-day in-sample fits can be
        # small but are always >= 5 rows here, so this is safe. Guard anyway:
        if self.use_batchnorm and self.training and x.shape[0] == 1:
            self.eval()
            out = self.network(x).squeeze(-1)
            self.train()
            return out
        return self.network(x).squeeze(-1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# LOGGER UTILITIES
# =============================================================================

def _git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "no-git"


def start_run(task, base_dir="runs"):
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(base_dir, task, run_id)
    os.makedirs(os.path.join(run_dir, "figures"), exist_ok=True)
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(
            {
                "task": task,
                "run_id": run_id,
                "created_at": datetime.datetime.now().isoformat(),
                "git_commit": _git_hash(),
                "seed": SEED,
                "device": describe_device(),
            },
            f,
            indent=2,
        )
    return run_dir, os.path.join(run_dir, "figures")


def save_json(out_dir, name, obj):
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path


# =============================================================================
# TRAINING UTILITIES
# =============================================================================

def train_one_epoch(model, X, y, opt):
    model.train()
    perm = torch.randperm(len(X), device=X.device)
    X, y = X[perm], y[perm]
    for i in range(0, len(X), BATCH_SIZE):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(X[i:i + BATCH_SIZE]), y[i:i + BATCH_SIZE])
        loss.backward()
        opt.step()


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(X).cpu().numpy()


# RMSE in percentage points of IV (x100), as in Jiang Tables 4-6.
def compute_rmse_pct(actuals, preds):
    """RMSE in percentage points of IV (matches Jiang 'RMSE (in %)')."""
    a = np.asarray(actuals)
    p = np.asarray(preds)
    if len(a) == 0:
        return None
    return float(np.sqrt(np.mean((a - p) ** 2))) * 100.0


def to_tensors(df, feat_cols, label_col):
    X = torch.tensor(df[feat_cols].values.astype(np.float32), device=DEVICE)
    y = torch.tensor(df[label_col].values.astype(np.float32), device=DEVICE)
    return X, y


def r_split(day_df, ratio=0.70, seed=None):
    """Random 70/30 split (Jiang Section 4.2, R-splitting)."""
    if seed is not None:
        np.random.seed(seed)
    perm = np.random.permutation(len(day_df))
    n = max(1, int(len(day_df) * ratio))
    return day_df.iloc[perm[:n]], day_df.iloc[perm[n:]]


# =============================================================================
# TABLE 6 HELPER: RMSE by Call/Put x ITM/ATM/OTM
# =============================================================================

def callput_bucket_rmses(test_df, sigma_market, sigma_hat):
    """
    Compute RMSE for each (cp_flag, moneyness_bucket) cell, mirroring the
    layout of Jiang Table 6 (Call: ITM/ATM/OTM ; Put: ITM/ATM/OTM).

    Returns a nested dict: {'C': {'ITM':..,'ATM':..,'OTM':..},
                            'P': {'ITM':..,'ATM':..,'OTM':..}}
    Cells with fewer than 2 observations are set to None.
    """
    cp_arr = test_df["cp_flag"].values
    mb_arr = test_df["moneyness_bucket"].values
    out = {}
    for cp in ["C", "P"]:
        out[cp] = {}
        for mb in ["ITM", "ATM", "OTM"]:
            mask = (cp_arr == cp) & (mb_arr == mb)
            if mask.sum() >= 2:
                out[cp][mb] = compute_rmse_pct(sigma_market[mask], sigma_hat[mask])
            else:
                out[cp][mb] = None
    return out


def aggregate_callput(daily_records):
    """
    Average the per-day Call/Put x bucket RMSEs over all days, producing a
    single Table 6-style summary for the whole sample period.
    """
    summary = {cp: {mb: [] for mb in ["ITM", "ATM", "OTM"]} for cp in ["C", "P"]}
    for r in daily_records:
        cpb = r.get("callput_bucket_rmses", {})
        for cp in ["C", "P"]:
            for mb in ["ITM", "ATM", "OTM"]:
                v = cpb.get(cp, {}).get(mb)
                if v is not None:
                    summary[cp][mb].append(v)
    return {
        cp: {
            mb: (float(np.mean(vals)) if vals else None)
            for mb, vals in summary[cp].items()
        }
        for cp, vals in summary.items()
    }


# =============================================================================
# MAIN TRAINING + TESTING LOOP
# =============================================================================

# Runs one framework end to end (see READ FIRST above).
def run_framework(
    df_all,
    label_col,
    fw_name,
    sigma_model_col,
    training_mode,
    out_dir,
    horizon="same_day",
    in_dim=2,
    feature_cols=None,
    log_every=25,
    dropout_p=0.0,
    use_batchnorm=False,
    hidden_sizes=(32, 16, 8),
    n_epochs=None,
    arch_tag=None,
    seed=None,
):
    """
    Train and test ONE framework across all trading days.

    Returns (daily_results, mean_oos_rmse).

    daily_results is a list of per-day dicts containing:
      date, insample_rmse_pct, outofsample_rmse_pct, n_train, n_test,
      bucket_rmses (ITM/ATM/OTM, as in the Colab JSON), and
      callput_bucket_rmses (Call/Put x ITM/ATM/OTM, new for Table 6).

    seed (Job 64, NEW): optional TRAINING seed (weight init + per-day shuffle).
    None (default) uses the module SEED=42, reproducing Jobs 56-63 exactly. When
    passed, the checkpoint tag gets f"_s{seed}" so seeds never share a checkpoint.

    arch_tag (Job 62, NEW): optional string (e.g. "64-32-16") appended to the
    checkpoint tag as f"_h{arch_tag}"; None leaves the tag unchanged.

    n_epochs (Job 58, NEW): per-day epoch count. None (default) falls back
    to the module constant N_EPOCHS (800), reproducing Job 56/57 exactly.
    Pass an int to train each day for that many epochs instead.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS if in_dim == 2 else FEATURE_COLS_HESTON

    epochs = N_EPOCHS if n_epochs is None else int(n_epochs)
    seed_val = SEED if seed is None else int(seed)

    # Tag encodes the regularization (dropout/BN, Week 18) AND, new in Job 58,
    # the epoch count -- but ONLY when n_epochs was explicitly passed, so a
    # call that omits n_epochs still produces the exact Job 56/57 tag/ckpt
    # filename (no "_ep800" suffix). This is what prevents two different
    # epoch-count runs at the SAME dropout value from clobbering each
    # other's checkpoint.
    reg_tag = ""
    if dropout_p and dropout_p > 0.0:
        reg_tag += f"_do{dropout_p:g}"
    if use_batchnorm:
        reg_tag += "_bn"
    if n_epochs is not None:
        reg_tag += f"_ep{int(n_epochs)}"
    # Job 62 (NEW): architecture tag, ONLY when passed, so Job 56-61 filenames
    # are unchanged. Prevents two architectures at the same (epochs, dropout)
    # from sharing a checkpoint (resuming a different-shape net would crash).
    if arch_tag:
        reg_tag += f"_h{arch_tag}"
    if seed is not None:                      # Job 64 (NEW): training-seed tag
        reg_tag += f"_s{int(seed)}"
    tag = f"{fw_name}_{training_mode}_{horizon}{reg_tag}"
    ckpt_path = os.path.join(out_dir, f"ckpt_{tag}.pt")
    results = []
    all_dates = sorted(df_all["date"].unique())

    print(f"\n{'=' * 60}")
    print(f"{fw_name} | {training_mode} | {horizon}  (device={describe_device()})")
    print(f"features={feature_cols}  label={label_col}  in_dim={in_dim}")
    print(f"hidden_sizes={tuple(hidden_sizes)}  dropout_p={dropout_p}  "
          f"use_batchnorm={use_batchnorm}  n_epochs={epochs}")
    print(f"{'=' * 60}", flush=True)

    # ---- model / optimizer setup + resume ----
    # Sequential: one network carried from day to day (day t starts from day t-1's weights).
    if training_mode == "sequential":
        # Seed before constructing the persistent model so its day-0 weight
        # init is deterministic and independent of anything that ran earlier
        # in this process. Without this, running two horizons back-to-back in
        # one process would give the sequential model different starting
        # weights, making even day-1 in-sample differ across horizons.
        torch.manual_seed(seed_val)
        np.random.seed(seed_val)
        model = JiangNN(in_dim=in_dim, hidden_sizes=hidden_sizes,
                        dropout_p=dropout_p, use_batchnorm=use_batchnorm).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=LR, eps=ADAM_EPS)
        start_idx = 0
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            results = ckpt.get("results", [])
            start_idx = ckpt.get("next_date_idx", 0)
            print(f"Resumed sequential run from date index {start_idx}", flush=True)
    else:  # independent
        model = None
        opt = None
        start_idx = 0
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            results = ckpt.get("results", [])
            start_idx = ckpt.get("next_date_idx", 0)
            print(f"Resumed independent run from date index {start_idx}", flush=True)

    t0 = time.perf_counter()

    for idx in range(start_idx, len(all_dates)):
        date = all_dates[idx]

        # ---- build train / test split for this horizon ----
        if horizon == "same_day":
            day_df = df_all[df_all["date"] == date].copy()
            if len(day_df) < 10:
                continue
            train_df, test_df = r_split(day_df, ratio=0.70, seed=seed_val)

        elif horizon == "one_day_ahead":
            train_df = df_all[df_all["date"] == date].copy()
            if idx + 1 < len(all_dates):
                test_df = df_all[df_all["date"] == all_dates[idx + 1]].copy()
            else:
                test_df = None

        # Five days ahead: train on day t, test on the 5th trading day after t (the horizon used from Week 18 on).
        elif horizon == "five_day_ahead":
            train_df = df_all[df_all["date"] == date].copy()
            if idx + 5 < len(all_dates):
                test_df = df_all[df_all["date"] == all_dates[idx + 5]].copy()
            else:
                test_df = None

        else:
            raise ValueError(f"Unknown horizon: {horizon}")

        # In-sample fit depends ONLY on day t. Train/record whenever day t has
        # enough data, regardless of whether a valid test day exists. This makes
        # the 1-day and 5-day in-sample fits identical (Jiang footnote 2): the
        # horizon only changes the test set, never the training set.
        if len(train_df) < 5:
            continue

        # Out-of-sample is computed only when a sufficiently large test day exists.
        have_test = test_df is not None and len(test_df) >= 5

        X_train, y_train = to_tensors(train_df, feature_cols, label_col)
        if have_test:
            X_test, _ = to_tensors(test_df, feature_cols, label_col)

        # ---- per-day reseed ----
        # Seed the RNG as a deterministic function of the calendar-day index
        # (not run history) so that day t's weight init and mini-batch shuffle
        # are identical regardless of horizon or which days were recorded
        # before it. This is what makes the 1-day and 5-day in-sample columns
        # bitwise identical, as Jiang footnote 2 implies they should be.
        # Reseeded by day index, so a day's shuffling does not depend on which days ran before it.
        torch.manual_seed(seed_val + idx)
        np.random.seed(seed_val + idx)

        # ---- independent training resets the net every day ----
        if training_mode == "independent":
            model = JiangNN(in_dim=in_dim, hidden_sizes=hidden_sizes,
                            dropout_p=dropout_p, use_batchnorm=use_batchnorm).to(DEVICE)
            opt = torch.optim.Adam(model.parameters(), lr=LR, eps=ADAM_EPS)

        # Train on day t's options: `epochs` passes, mini-batches of BATCH_SIZE = 32.
        for _ in range(epochs):
            train_one_epoch(model, X_train, y_train, opt)

        # ---- in-sample RMSE (Table 4) ----
        ins_preds = predict(model, X_train)
        if sigma_model_col:
            # KEY: residual frameworks (BS+NN, Heston+NN) add the model IV back before scoring, so every RMSE
            # is on market IV. Pure NN and HestonFeature pass sigma_model_col=None and predict market IV directly.
            ins_hat = train_df[sigma_model_col].values + ins_preds
        else:
            ins_hat = ins_preds
        ins_rmse = compute_rmse_pct(train_df["sigma_market"].values, ins_hat)

        # ---- out-of-sample RMSE (Table 5) ----
        # Only computed when a valid test day exists. When it does not (the last
        # 1 day for one_day_ahead, the last 5 days for five_day_ahead), the
        # out-of-sample fields are None but the in-sample fit is still recorded.
        if have_test:
            oos_preds = predict(model, X_test)
            if sigma_model_col:
                # Out-of-sample: uses the TEST day's own model IV (open question 6 in the overview).
                oos_hat = test_df[sigma_model_col].values + oos_preds
            else:
                oos_hat = oos_preds
            sigma_mkt = test_df["sigma_market"].values
            oos_rmse = compute_rmse_pct(sigma_mkt, oos_hat)

            # ---- ITM/ATM/OTM buckets (as in the Colab JSON) ----
            mb_arr = test_df["moneyness_bucket"].values
            bucket_rmses = {}
            for mb in ["ITM", "ATM", "OTM"]:
                mask = mb_arr == mb
                if mask.sum() >= 2:
                    bucket_rmses[mb] = compute_rmse_pct(sigma_mkt[mask], oos_hat[mask])

            # ---- Call/Put x bucket (Table 6) ----
            cp_buckets = callput_bucket_rmses(test_df, sigma_mkt, oos_hat)
            n_test = int(len(test_df))
        else:
            oos_rmse = None
            bucket_rmses = {}
            cp_buckets = {
                cp: {mb: None for mb in ["ITM", "ATM", "OTM"]} for cp in ["C", "P"]
            }
            n_test = 0

        results.append({
            "date": str(pd.Timestamp(date).date()),
            "insample_rmse_pct": ins_rmse,
            "outofsample_rmse_pct": oos_rmse,
            "n_train": int(len(train_df)),
            "n_test": n_test,
            "bucket_rmses": bucket_rmses,
            "callput_bucket_rmses": cp_buckets,
        })

        # ---- checkpoint ----
        if (idx + 1) % 10 == 0:
            save = {"results": results, "next_date_idx": idx + 1}
            if training_mode == "sequential":
                save["model_state"] = model.state_dict()
                save["opt_state"] = opt.state_dict()
            torch.save(save, ckpt_path)

        # ---- progress ----
        if (idx + 1) % log_every == 0 or idx == len(all_dates) - 1:
            elapsed = time.perf_counter() - t0
            done = idx + 1 - start_idx
            rate = done / elapsed if elapsed > 0 else 0
            remaining = len(all_dates) - idx - 1
            eta = remaining / rate if rate > 0 else 0
            eta_str = f"{eta / 3600:.1f}hr" if eta > 5400 else f"{eta / 60:.0f}min"
            _oos_vals = [r["outofsample_rmse_pct"] for r in results
                         if r["outofsample_rmse_pct"] is not None]
            avg_oos = np.mean(_oos_vals) if _oos_vals else float("nan")
            oos_str = f"{oos_rmse:.3f}%" if oos_rmse is not None else "  n/a "
            print(
                f"  [{idx + 1:4d}/{len(all_dates)}] {pd.Timestamp(date).date()}  "
                f"in={ins_rmse:.3f}%  oos={oos_str}  "
                f"avg_oos={avg_oos:.3f}%  rate={rate * 60:.1f}/min  ETA={eta_str}",
                flush=True,
            )

    # ---- final checkpoint ----
    save = {"results": results, "next_date_idx": len(all_dates)}
    if training_mode == "sequential":
        save["model_state"] = model.state_dict()
        save["opt_state"] = opt.state_dict()
    torch.save(save, ckpt_path)

    _ins_vals = [r["insample_rmse_pct"] for r in results
                 if r["insample_rmse_pct"] is not None]
    _oos_vals = [r["outofsample_rmse_pct"] for r in results
                 if r["outofsample_rmse_pct"] is not None]
    mean_ins = float(np.mean(_ins_vals)) if _ins_vals else float("nan")
    mean_oos = float(np.mean(_oos_vals)) if _oos_vals else float("nan")
    print(f"\n{tag}")
    print(f"  Table 4 in-sample:     {mean_ins:.3f}%  (n={len(_ins_vals)} days)")
    print(f"  Table 5 out-of-sample: {mean_oos:.3f}%  (n={len(_oos_vals)} days)", flush=True)

    return results, mean_oos
