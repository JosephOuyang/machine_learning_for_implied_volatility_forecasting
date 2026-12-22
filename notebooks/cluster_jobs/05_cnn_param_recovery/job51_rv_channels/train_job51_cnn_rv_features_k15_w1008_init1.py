#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 51: realized-variance channels (Section 7)
# Changed vs Job 50: 5 input channels instead of 2: price, r_t^2/dt, 5-day and 60-day rolling
#          realized variance, and the daily change in their gap (aimed at mean reversion, kappa).
#          The first 59 days are trimmed so every 60-day value is a true 60-day average (948 days).
# Result:  56.6% (vs 57.7%). The RV channels help on their own, but the trim costs about as much
#          (Job 52 isolates the trim). Kept as the second candidate; Job 55 deploys it.
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
Job 51: adds multi-scale realized-variance features (Joseph's rolling-
mean idea, discussed and refined with Schafer in the Week 21 meeting)
to the WINNING CNN configuration found so far -- kernel_size=15, window
length=1008, avg-pool-only, init-1.

FEATURE DESIGN, PER THE MEETING DISCUSSION:
  Two new channels, computed as rolling means of the EXISTING daily
  variance channel (r_t^2/dt):
    RV_short: 5-day rolling mean  (short-term realized variance)
    RV_long:  60-day rolling mean (long-term / baseline realized variance)
  A THIRD new channel: the derivative of the gap between them,
    derivative[t] = (RV_short[t]-RV_long[t]) - (RV_short[t-1]-RV_long[t-1])
  intended to expose mean-reversion SPEED directly (how fast elevated
  short-term variance decays back toward the long-term baseline).

  The GAP ITSELF (RV_short - RV_long) is DELIBERATELY NOT included as
  its own channel. Both Joseph and Schafer agreed in the meeting this
  is redundant: "with the linear combinations that it takes, it will
  already capture the difference" -- any single linear layer can form
  RV_short - RV_long on its own once both are present as inputs, so
  exposing it adds no new information.

  The DERIVATIVE, in contrast, IS included, despite Schafer noting a
  CNN should in principle be able to compute local differences itself
  ("it should also be able to access the derivative information by
  just setting the weights appropriately"). His conclusion was still
  to test it explicitly: "I totally agree this could be a really
  useful feature to include... I would certainly implement that and
  see what it does" -- a theoretically-redundant feature can still
  speed up or improve optimization in practice, which is exactly what
  this job tests.

NO EXPANDING-WINDOW APPROXIMATION: the first RV_LONG_WINDOW-1 (59)
days are DROPPED ENTIRELY rather than approximated with a partial
(expanding) average. RV_long needs 60 trailing days to be a true
60-day realized-variance estimate; for days 1-59 of the series that
estimate would rest on fewer than 60 real observations -- a genuine,
if honest, approximation, but not the statistic it claims to be. Since
window=1008 already gives ample margin, this project chooses to trim
those 59 days away rather than expose an approximated value: EVERY
value in every exposed channel (RV_short, RV_long, and the derivative)
is a TRUE full-window statistic, computed entirely from real, observed
days. This costs 59 of 1008 days (window is EFFECTIVELY 948 days, not
1008) but keeps the feature set free of any partial-window artifact.
No external data or new data generation is needed either way -- the
59 dropped days come from the EXISTING week30_training_set_w1008.csv,
not from missing history. Identically applicable to real market data:
just discard the first 59 days of any computed rolling-feature series
the same way. derivative[0] = 0 by boundary convention at the NEW
start (day 60 of the original series) -- the day immediately before it
was dropped, so there's no true prior gap to difference against there.

INPUT SHAPE: 5 channels x 948 days (1007 - 59, after trimming):
    channel 0: price (S_62..S_1008, /100 for init-1)
    channel 1: daily variance r_t^2/dt (days 61..1007 of the return series)
    channel 2: RV_short (5-day rolling mean of channel 1, true window throughout)
    channel 3: RV_long  (60-day rolling mean of channel 1, true window throughout)
    channel 4: derivative of (RV_short - RV_long), day-over-day first
               differences, all TRUE (no expanding-window contamination)

ARCHITECTURE: Job 50's winning config -- 6 dilated conv layers
(dilation 1,2,4,8,16,32), kernel_size=15, base_channels=32, avg-pool-
only, dropout=0.1, dense head (6->256->5). ONLY in_channels changes
(2 -> 5) to accommodate the new channels; everything else identical.

DATA: week30_training_set_w1008.csv (Job 30's master series). Reuses
Job 47/50's already-cached raw-price npy (avoids re-parsing the ~27GB
CSV a third time).

MEMORY: 5 channels (vs Job 47/50's 2) means the feature tensor is
roughly 2.5x larger (~60GB for X alone at N=3M, L=1007, 5 channels,
float32). mem sized up accordingly (160GB) with prompt deletion of
intermediate arrays during construction (lesson from the Job 33/34 OOM).

HELD CONSTANT vs Job 50 (kernel=15 arm): base_channels=32,
num_conv_layers=6, dilation 1..32, pooling=avg-only, dropout=0.1,
kernel_size=15, seed=42, 200 epochs, batch 2048, lr 1e-3, 70/30 split,
init-1 scale. ONLY the input channels (2 -> 5) differ.

Outputs (same set as every prior CNN job): paramnet_w1008_final.pt,
_checkpoint.pt, _curves.json, _metrics.csv, _summary.json,
_predictions.csv, features_w1008.npy / labels_w1008.npy (RAW-price
cache, reused from Job 47/50).
"""

import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

N_ROWS = 3_000_000
DT = 1.0 / 252.0            # MUST match Job 21/30's simulation dt
# KEY (vs Job 50): rolling windows for the two realized-variance channels.
RV_SHORT_WINDOW = 5
RV_LONG_WINDOW = 60
DATA_DIR = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30"
OUT_DIR  = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/51"
# Job 47/50 already cached raw prices for w1008 (the ~27GB master CSV).
CACHE_FALLBACK_DIRS = [
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/47",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/50",
]

INPUT_TRANSFORM = "s_div_100_start_1"              # init-1: price channel / 100
FEATURE_SET = "price_sqret_rv5_rv60_derivgap_over_dt"   # NEW -- 5-channel feature set
ARCH = "cnn1d"                                     # same family as Job 43/44
POOLING = "avg_only"                               # matching the winning config

PARAM_BOUNDS = {
    "kappa": (0.0,   2.0),
    "theta": (0.0,   0.5),
    "xi":    (0.0,   0.5),
    "rho":   (-0.95, 0.0),
    "v0":    (0.05,  0.5),
}
PARAM_ORDER = ["kappa", "theta", "xi", "rho", "v0"]
OUT_DIM = len(PARAM_ORDER)
CSV_CHUNK = 50_000


# ------------------------------------------------------------------------
# Network: IDENTICAL to Job 43/44/47/48/49/50 except in_channels (5, not
# 2) and kernel_size (default 15, matching Job 50's winning arm).
# ------------------------------------------------------------------------
class CNNParamNet(nn.Module):
    def __init__(self, in_channels=5, base_channels=32, num_conv_layers=6,
                kernel_size=15, hidden_dim=256, latent_dim=6, out_dim=OUT_DIM,
                dropout=0.1):
        super().__init__()
        conv_blocks = []
        in_ch = in_channels
        for i in range(num_conv_layers):
            dilation = 2 ** i
            padding = dilation * (kernel_size - 1) // 2   # 'same' length
            conv_blocks += [
                nn.Conv1d(in_ch, base_channels, kernel_size,
                         padding=padding, dilation=dilation),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_ch = base_channels
        self.conv = nn.Sequential(*conv_blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)     # avg-only
        self.to_latent = nn.Linear(base_channels, latent_dim)   # linear latent
        self.head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),      # linear output
        )
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x):
        """x: (batch, 5, L). Returns the 6-dim latent."""
        h = self.conv(x)
        h = self.pool(h).squeeze(-1)             # (batch, base_channels)
        return self.to_latent(h)                 # (batch, 6)

    def forward(self, x):
        z = self.encode(x)
        return self.head(z), z

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def ensure_npy_cache(window, csv_path, feat_path, lab_path):
    if os.path.exists(feat_path) and os.path.exists(lab_path):
        print(f"Using cached {feat_path} and {lab_path}")
        return
    print(f"Converting {csv_path} -> npy (one-time; this is the largest "
          f"CSV in the project family, ~27GB -- may take a while)...")
    t0 = time.perf_counter()
    price_cols = [f"S_{i+1:04d}" for i in range(window)]
    feat_tmp, lab_tmp = feat_path + ".tmp.npy", lab_path + ".tmp.npy"
    feats = np.lib.format.open_memmap(
        feat_tmp, mode="w+", dtype=np.float32, shape=(N_ROWS, window))
    labs = np.lib.format.open_memmap(
        lab_tmp, mode="w+", dtype=np.float32, shape=(N_ROWS, OUT_DIM))
    r0 = 0
    dtype_map = {c: np.float32 for c in PARAM_ORDER + price_cols}
    for chunk in pd.read_csv(csv_path, usecols=PARAM_ORDER + price_cols,
                              dtype=dtype_map, chunksize=CSV_CHUNK):
        n = len(chunk)
        feats[r0:r0 + n] = chunk[price_cols].to_numpy(dtype=np.float32)
        labs[r0:r0 + n]  = chunk[PARAM_ORDER].to_numpy(dtype=np.float32)
        r0 += n
        if r0 % 500_000 < CSV_CHUNK:
            print(f"  ...converted {r0:,} rows "
                  f"({time.perf_counter()-t0:.1f}s)", flush=True)
    assert r0 == N_ROWS, f"expected {N_ROWS:,} rows, got {r0:,}"
    feats.flush(); labs.flush()
    del feats, labs
    os.rename(feat_tmp, feat_path)
    os.rename(lab_tmp, lab_path)
    print(f"Conversion done in {(time.perf_counter()-t0)/60:.1f} min")


def r_split_indices(n, train_frac=0.70, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(train_frac * n)
    return idx[:n_train].copy(), idx[n_train:].copy()


@torch.no_grad()
def eval_mse(model, X, Y, idx, device, batch_size):
    model.eval()
    sse, n = 0.0, 0
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        xb = X[b].to(device, non_blocking=True)
        yb = Y[b].to(device, non_blocking=True)
        y_hat, _ = model(xb)
        sse += F.mse_loss(y_hat, yb, reduction="sum").item()
        n += yb.numel()
    return sse / n


def train_one_epoch(model, X, Y, train_idx, opt, device, batch_size, gen):
    model.train()
    order = train_idx[torch.randperm(len(train_idx), generator=gen)]
    n_full = (len(order) // batch_size) * batch_size
    for s in range(0, n_full, batch_size):
        b = order[s:s + batch_size]
        xb = X[b].to(device, non_blocking=True)
        yb = Y[b].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        y_hat, _ = model(xb)
        loss = F.mse_loss(y_hat, yb)
        loss.backward()
        opt.step()


@torch.no_grad()
def predict(model, X, idx, device, batch_size):
    model.eval()
    out = np.empty((len(idx), OUT_DIM), dtype=np.float32)
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        y_hat, _ = model(X[b].to(device, non_blocking=True))
        out[s:s + len(b)] = y_hat.cpu().numpy()
    return out


# Rolling mean; before a full window it averages what is available (those days are trimmed for RV60).
def rolling_mean_expanding_start(v, k):
    """v: (N, L) float32. Returns (N, L) float32: trailing k-day rolling
    mean, using an EXPANDING window (average over whatever days are
    available) for the first k-1 positions, a true fixed k-day window
    from position k onward. Matches pandas .rolling(k, min_periods=1).
    No external data needed -- self-contained within v's own length."""
    N, L = v.shape
    csum0 = np.zeros((N, L + 1), dtype=np.float32)
    np.cumsum(v, axis=1, out=csum0[:, 1:])
    out = np.empty((N, L), dtype=np.float32)
    if k >= L:
        # window never fills within the series -- every position is
        # expanding (average of all days seen so far, t=1..L)
        for t in range(1, L + 1):
            out[:, t - 1] = csum0[:, t] / t
    else:
        for t in range(1, k):                  # expanding part: t=1..k-1 (1-indexed)
            out[:, t - 1] = csum0[:, t] / t
        out[:, k - 1:] = (csum0[:, k:] - csum0[:, :L - k + 1]) / k   # full window: t=k..L
    del csum0
    return out


def build_sequence_features(prices, price_scale_divisor):
    """prices: (N, W) raw float32. Returns (N, 5, W-1-TRIM) float32,
    TRIM=RV_LONG_WINDOW-1=59 days DROPPED (not expanding-approximated)
    so every exposed value is a TRUE full-window statistic:
    channel 0 = price (scaled); channel 1 = r_t^2/dt;
    channel 2 = RV_short (5-day rolling mean, true window throughout);
    channel 3 = RV_long (60-day rolling mean, true window throughout);
    channel 4 = derivative of (RV_short - RV_long), all true differences.

    MEMORY: writes DIRECTLY into a pre-allocated (N, 5, OUT_LEN) output
    array, one channel at a time, deleting each large intermediate the
    moment it's consumed. This matters because NumPy slicing (e.g.
    array[:, TRIM:]) creates a VIEW, not a copy -- the original job 51
    submission stacked several "trimmed" arrays via np.stack, but each
    one secretly still held its FULL untrimmed buffer alive (views don't
    shrink the underlying allocation), so peak memory was far higher
    than the trimmed shape suggested. This caused an OOM even at
    mem=160GB. Writing into a pre-allocated output and freeing sources
    immediately keeps at most ~1-2 full-length working arrays alive
    alongside the (unavoidable) final output tensor."""
    N, W = prices.shape
    # KEY: drop the first 59 days so the 60-day channel is never a partial average.
    TRIM = RV_LONG_WINDOW - 1   # 59 -- drop days whose RV_long isn't a true window
    OUT_LEN = (W - 1) - TRIM
    X = np.empty((N, 5, OUT_LEN), dtype=np.float32)

    n_bad = int((prices <= 0.0).sum())
    if n_bad:
        rows_bad = int(np.unique(np.where(prices <= 0.0)[0]).size)
        print(f"WARNING: {n_bad} non-positive price entries across "
              f"{rows_bad} rows; clamping to 1e-8 (should not happen on "
              f"Job 30's retry-safe data -- investigate if this fires).",
              flush=True)
        np.clip(prices, 1e-8, None, out=prices)

    logp = np.log(prices, dtype=np.float32)
    rets = np.diff(logp, axis=1)
    del logp
    daily_var_full = (rets * rets / DT).astype(np.float32)   # (N, W-1)
    del rets

    # rolling_mean_expanding_start's FULL-WINDOW part (positions >= k-1) is
    # always a TRUE k-day average regardless of what happens before it --
    # only the pre-trim positions (< TRIM) would have been expanding
    # approximations, and those never make it into X below.
    rv_short_full = rolling_mean_expanding_start(daily_var_full, RV_SHORT_WINDOW)
    X[:, 2, :] = rv_short_full[:, TRIM:]
    del rv_short_full

    rv_long_full = rolling_mean_expanding_start(daily_var_full, RV_LONG_WINDOW)
    X[:, 3, :] = rv_long_full[:, TRIM:]
    del rv_long_full

    X[:, 1, :] = daily_var_full[:, TRIM:]
    del daily_var_full

    X[:, 0, :] = prices[:, 1 + TRIM:] / price_scale_divisor

    # gap/derivative computed from the ALREADY-TRIMMED channels now sitting
    # in X -- both rv_short and rv_long are true-window values throughout,
    # so no untrimmed gap/derivative array is ever needed.
    gap = X[:, 2, :] - X[:, 3, :]
    deriv = np.zeros((N, OUT_LEN), dtype=np.float32)
    # Channel 4: day-to-day change in (RV5 - RV60), i.e. how fast short-run variance moves toward long-run.
    deriv[:, 1:] = gap[:, 1:] - gap[:, :-1]
    # the day immediately before the new start was itself dropped, so its
    # gap (needed for the new first day's first-difference) was never a
    # true value either -- boundary position stays 0 by construction
    X[:, 4, :] = deriv
    del gap, deriv

    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=1008, choices=[1008])
    parser.add_argument("--kernel_size", type=int, default=15)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--num_conv_layers", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_frac", type=float, default=0.70)
    args = parser.parse_args()
    W = args.window
    TAG = f"w{W:04d}"
    TRIM = RV_LONG_WINDOW - 1        # 59 -- days dropped (see build_sequence_features)
    SEQ_LEN = W - 1 - TRIM           # 948 for W=1008
    IN_CHANNELS = 5

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path  = os.path.join(DATA_DIR, f"week30_training_set_{TAG}.csv")
    feat_path = os.path.join(OUT_DIR, f"features_{TAG}.npy")   # raw-price cache
    lab_path  = os.path.join(OUT_DIR, f"labels_{TAG}.npy")
    for fb in CACHE_FALLBACK_DIRS:
        fbf = os.path.join(fb, f"features_{TAG}.npy")
        fbl = os.path.join(fb, f"labels_{TAG}.npy")
        if not (os.path.exists(feat_path) and os.path.exists(lab_path)) \
                and os.path.exists(fbf) and os.path.exists(fbl):
            print(f"Reusing raw-price caches from {fb} "
                  f"(avoids re-parsing the 27GB CSV)")
            feat_path, lab_path = fbf, fbl
            break

    ckpt_path        = os.path.join(OUT_DIR, f"paramnet_{TAG}_checkpoint.pt")
    final_model_path = os.path.join(OUT_DIR, f"paramnet_{TAG}_final.pt")
    curves_path      = os.path.join(OUT_DIR, f"paramnet_{TAG}_curves.json")
    metrics_path     = os.path.join(OUT_DIR, f"paramnet_{TAG}_metrics.csv")
    summary_path     = os.path.join(OUT_DIR, f"paramnet_{TAG}_summary.json")
    preds_path       = os.path.join(OUT_DIR, f"paramnet_{TAG}_predictions.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Input convention: price channel divided by 100, starts at ~1.0; "
          f"+ daily variance + RV5 + RV60 + derivative(RV5-RV60) channels")
    print(f"Architecture: CNN1D (Job 50's kernel_size={args.kernel_size} arm), "
          f"{args.num_conv_layers} dilated conv layers, "
          f"base_channels={args.base_channels}, pooling=avg-only, "
          f"dropout={args.dropout}, in_channels={IN_CHANNELS}")
    receptive_field = 1 + (args.kernel_size - 1) * (2 ** args.num_conv_layers - 1)
    print(f"Receptive field: ~{receptive_field} days; window is {SEQ_LEN} days")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    assert os.path.exists(csv_path) or (
        os.path.exists(feat_path) and os.path.exists(lab_path)), (
        f"neither {csv_path} nor npy caches found -- did Job 30 finish?")
    ensure_npy_cache(W, csv_path, feat_path, lab_path)

    t0 = time.perf_counter()
    prices = np.load(feat_path)
    Y_raw = torch.from_numpy(np.load(lab_path))
    print(f"Loaded prices={prices.shape} Y={tuple(Y_raw.shape)} "
          f"in {time.perf_counter()-t0:.1f}s")

    t0 = time.perf_counter()
    X_np = build_sequence_features(prices, price_scale_divisor=100.0)  # init-1 (no defensive .copy() -- prices is discarded right after)
    del prices
    X = torch.from_numpy(X_np)
    del X_np
    assert tuple(X.shape[1:]) == (IN_CHANNELS, SEQ_LEN)
    print(f"Built 5-channel sequence (59 leading days dropped, all values "
          f"TRUE full-window statistics): X={tuple(X.shape)} "
          f"in {time.perf_counter()-t0:.1f}s")

    lo = torch.tensor([PARAM_BOUNDS[k][0] for k in PARAM_ORDER])
    hi = torch.tensor([PARAM_BOUNDS[k][1] for k in PARAM_ORDER])
    # Labels scaled to [0, 1] by the sampling bounds.
    Y = (Y_raw - lo) / (hi - lo)

    tr_np, te_np = r_split_indices(N_ROWS, args.train_frac, seed=SEED)
    train_idx = torch.from_numpy(tr_np)
    test_idx  = torch.from_numpy(te_np)
    print(f"R-split: train={len(train_idx):,}  test={len(test_idx):,}")

    model = CNNParamNet(in_channels=IN_CHANNELS, base_channels=args.base_channels,
                        num_conv_layers=args.num_conv_layers,
                        kernel_size=args.kernel_size,
                        hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
                        dropout=args.dropout).to(device)
    print(f"Model: (5,{SEQ_LEN}) -> conv[{args.num_conv_layers}x"
          f"{args.base_channels}ch, k={args.kernel_size}] -> avgpool -> "
          f"{args.latent_dim} -> {args.hidden_dim} -> {OUT_DIM}  "
          f"({model.count_params():,} params)")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(SEED)

    start_epoch = 1
    train_curve, test_curve = [], []
    cumulative_seconds = 0.0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("input_transform") != INPUT_TRANSFORM or \
                ckpt.get("feature_set") != FEATURE_SET or \
                ckpt.get("arch") != ARCH or \
                ckpt.get("pooling") != POOLING or \
                ckpt.get("kernel_size") != args.kernel_size:
            raise SystemExit(
                f"{ckpt_path} was written with input_transform="
                f"{ckpt.get('input_transform')!r}, feature_set="
                f"{ckpt.get('feature_set')!r}, arch={ckpt.get('arch')!r}, "
                f"pooling={ckpt.get('pooling')!r}, kernel_size="
                f"{ckpt.get('kernel_size')!r}, which does not match this "
                f"job's ({INPUT_TRANSFORM!r}, {FEATURE_SET!r}, {ARCH!r}, "
                f"{POOLING!r}, {args.kernel_size}). Move the checkpoint "
                f"aside and resubmit.")
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        start_epoch = ckpt["epoch"] + 1
        train_curve = ckpt["train_curve"]
        test_curve = ckpt["test_curve"]
        cumulative_seconds = ckpt.get("cumulative_seconds", 0.0)
        print(f"Resumed from epoch {ckpt['epoch']} "
              f"(cumulative {cumulative_seconds/3600:.2f}h)")
    else:
        print("No checkpoint found -- training from scratch.")

    if start_epoch > args.epochs:
        print("Checkpoint already at target epoch count -- nothing to do.")
    else:
        t0 = time.perf_counter()
        for ep in range(start_epoch, args.epochs + 1):
            train_one_epoch(model, X, Y, train_idx, opt, device,
                            args.batch_size, g)
            train_mse = eval_mse(model, X, Y, train_idx, device, 4096)
            test_mse  = eval_mse(model, X, Y, test_idx, device, 4096)
            train_curve.append(train_mse)
            test_curve.append(test_mse)

            elapsed = time.perf_counter() - t0
            print(f"epoch {ep:3d}/{args.epochs} | train_mse={train_mse:.6e} | "
                  f"test_mse={test_mse:.6e} | "
                  f"cum_time={(cumulative_seconds+elapsed)/3600:.2f}h",
                  flush=True)

            tmp = ckpt_path + ".tmp"
            torch.save({
                "epoch": ep,
                "model_state": model.state_dict(),
                "opt_state": opt.state_dict(),
                "train_curve": train_curve,
                "test_curve": test_curve,
                "cumulative_seconds": cumulative_seconds + elapsed,
                "base_channels": args.base_channels,
                "num_conv_layers": args.num_conv_layers,
                "kernel_size": args.kernel_size,
                "hidden_dim": args.hidden_dim,
                "latent_dim": args.latent_dim,
                "dropout": args.dropout,
                "seq_len": SEQ_LEN,
                "in_channels": IN_CHANNELS,
                "input_transform": INPUT_TRANSFORM,
                "feature_set": FEATURE_SET,
                "arch": ARCH,
                "pooling": POOLING,
            }, tmp)
            os.rename(tmp, ckpt_path)
            pd.DataFrame({"epoch": range(1, len(train_curve) + 1),
                          "train_mse": train_curve,
                          "test_mse": test_curve}).to_csv(metrics_path,
                                                          index=False)

    torch.save({
        "model_state": model.state_dict(),
        "base_channels": args.base_channels,
        "num_conv_layers": args.num_conv_layers,
        "kernel_size": args.kernel_size,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "dropout": args.dropout,
        "seq_len": SEQ_LEN,
        "in_channels": IN_CHANNELS,
        "out_dim": OUT_DIM,
        "param_order": PARAM_ORDER,
        "param_bounds": PARAM_BOUNDS,
        "input_transform": INPUT_TRANSFORM,
        "feature_set": FEATURE_SET,
        "arch": ARCH,
        "pooling": POOLING,
        "label_transform": "minmax_by_param_bounds",
    }, final_model_path)

    with open(curves_path, "w") as f:
        json.dump({"train_mse_by_epoch": train_curve,
                   "test_mse_by_epoch": test_curve}, f, indent=2)

    pred_scaled = torch.from_numpy(predict(model, X, test_idx, device, 4096))
    pred_orig = pred_scaled * (hi - lo) + lo
    actual_orig = Y_raw[test_idx]
    per_param_rmse = torch.sqrt(((pred_orig - actual_orig) ** 2).mean(dim=0))
    preds_df = pd.DataFrame({"row_id": test_idx.numpy()})
    for j, k in enumerate(PARAM_ORDER):
        preds_df[f"actual_{k}"] = actual_orig[:, j].numpy()
        preds_df[f"pred_{k}"]   = pred_orig[:, j].numpy()
    preds_df.to_csv(preds_path, index=False)
    print(f"Saved test-set actual-vs-predicted -> {preds_path}")

    summary = {
        "window": W,
        "seq_len": SEQ_LEN,
        "in_channels": IN_CHANNELS,
        "input_transform": INPUT_TRANSFORM,
        "feature_set": FEATURE_SET,
        "arch": ARCH,
        "pooling": POOLING,
        "base_channels": args.base_channels,
        "num_conv_layers": args.num_conv_layers,
        "kernel_size": args.kernel_size,
        "receptive_field_days": receptive_field,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "dropout": args.dropout,
        "n_params": model.count_params(),
        "epochs_completed": len(train_curve),
        "epochs_target": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "final_train_mse": train_curve[-1] if train_curve else None,
        "final_test_mse": test_curve[-1] if test_curve else None,
        "per_param_test_rmse_original_units": {
            k: float(per_param_rmse[j]) for j, k in enumerate(PARAM_ORDER)},
        "device": str(device),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved final model:  {final_model_path}")
    print(f"Final train MSE: {summary['final_train_mse']:.6e}")
    print(f"Final test MSE:  {summary['final_test_mse']:.6e}")


if __name__ == "__main__":
    main()
