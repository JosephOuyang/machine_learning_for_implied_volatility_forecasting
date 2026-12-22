#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 50: the deployed CNN (Section 7)
# Changed vs Job 44: 1,008-day window (Job 47: window length is the strongest lever) and a kernel
#          sweep, 9 and 15. Everything else as Job 44 (2 channels, 6 dilated layers, average pooling).
# Result:  kernel 15 wins: mean variance explained 57.7%. This checkpoint
#          (paramnet_w1008_k15_final.pt) is the model Job 54 deploys on real S&P 100 history.
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
Job 50: Job 47's w1008 setup (Job 43/44's architecture, full 1008-day
window, init-1), with kernel_size now a CLI-configurable sweep over
{9, 15} instead of fixed at 3. Tests whether kernel widening and window
lengthening COMBINE, in the one regime where they plausibly should.

WHY THIS REGIME IS DIFFERENT FROM JOB 49:
  At w0252/w0504, kernel_size=9 already gave a receptive field (505
  days) that EXCEEDS the entire window -- so widening further (Job 49,
  k=15) mostly re-covers ground already covered, predicting modest
  gains at best (see Job 49 docstring).
  At w1008 (1007 days), NEITHER k=9 (RF=505) NOR k=15 (RF=883) reaches
  the full window -- so kernel widening here genuinely extends how much
  NEW calendar time becomes visible to a single position, rather than
  re-covering already-visible ground. This is the one setting where the
  two independently-validated positive levers (longer window: Job 47's
  +9.3pp kappa VE over w0504; wider kernel: Job 48's +1.0pp kappa VE at
  w0504) can plausibly compound rather than merely stack redundantly.
  This is the strongest candidate so far for further moving kappa.

CACHE REUSE: Job 47 already converted and cached the w1008 raw-price
npy (the ~27GB master CSV, the largest file in the project); this job
reuses that cache directly rather than re-parsing the CSV a second time.

HELD CONSTANT vs Job 47: base_channels=32, num_conv_layers=6, dilation
1,2,4,8,16,32, pooling=avg-only, dropout=0.1, price+squared-log-
returns/dt features, week30_training_set_w1008.csv, seed 42, 200
epochs, batch 2048, lr 1e-3, 70/30 split, init-1 scale. ONLY
kernel_size (9 or 15, swept via SLURM array) differs from Job 47's
fixed kernel_size=3.

Outputs (same set as every prior CNN job): paramnet_w1008_final.pt,
_checkpoint.pt, _curves.json, _metrics.csv, _summary.json,
_predictions.csv, features_w1008.npy / labels_w1008.npy (reused from
Job 47's cache when present).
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
DATA_DIR = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30"
OUT_DIR  = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/50"
# Job 47 already cached raw prices for w1008 (the ~27GB master CSV).
CACHE_FALLBACK_DIRS = [
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/47",
]

INPUT_TRANSFORM = "s_div_100_start_1"              # init-1: price channel / 100
FEATURE_SET = "price_and_sqreturns_over_dt"        # same feature pair as Jobs 37-49
ARCH = "cnn1d"                                     # same family as Job 43/44
# Average pooling only (Jobs 45-46 tried average + max pooling with more layers: worse).
POOLING = "avg_only"                               # matching Job 43/44/47/48/49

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
# Network: IDENTICAL to Job 43/44/47/48/49; kernel_size configurable
# via CLI (required here, not defaulted, since this job's whole point
# is sweeping it).
# ------------------------------------------------------------------------
class CNNParamNet(nn.Module):
    def __init__(self, in_channels=2, base_channels=32, num_conv_layers=6,
                kernel_size=9, hidden_dim=256, latent_dim=6, out_dim=OUT_DIM,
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
        """x: (batch, 2, L). Returns the 6-dim latent."""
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


def build_sequence_features(prices, price_scale_divisor):
    """prices: (N, W) raw float32. Returns (N, 2, W-1) float32:
    channel 0 = price[1:] (S_2..S_W, scaled); channel 1 = r_t^2/dt."""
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
    sq_rets_over_dt = (rets * rets / DT).astype(np.float32)
    del rets

    price_aligned = (prices[:, 1:] / price_scale_divisor).astype(np.float32)
    X = np.stack([price_aligned, sq_rets_over_dt], axis=1).astype(np.float32)
    del price_aligned, sq_rets_over_dt
    return X


def main():
    parser = argparse.ArgumentParser()
    # KEY (vs Job 44): window fixed at 1,008 days; the array sweeps kernel size (9, 15).
    parser.add_argument("--window", type=int, default=1008, choices=[1008])
    parser.add_argument("--kernel_size", type=int, required=True, choices=[9, 15])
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
    SEQ_LEN = W - 1

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path  = os.path.join(DATA_DIR, f"week30_training_set_{TAG}.csv")
    feat_path = os.path.join(OUT_DIR, f"features_{TAG}.npy")
    lab_path  = os.path.join(OUT_DIR, f"labels_{TAG}.npy")
    for fb in CACHE_FALLBACK_DIRS:
        fbf = os.path.join(fb, f"features_{TAG}.npy")
        fbl = os.path.join(fb, f"labels_{TAG}.npy")
        if not (os.path.exists(feat_path) and os.path.exists(lab_path)) \
                and os.path.exists(fbf) and os.path.exists(fbl):
            print(f"Reusing raw-price caches from {fb} "
                  f"(Job 47's w1008 cache -- avoids re-parsing the 27GB CSV)")
            feat_path, lab_path = fbf, fbl
            break

    # kernel_size-specific artifact names: with a shared TAG (w1008) but
    # varying kernel_size, checkpoints must not collide between the two
    # array tasks writing to the SAME OUT_DIR.
    KTAG = f"{TAG}_k{args.kernel_size}"
    ckpt_path        = os.path.join(OUT_DIR, f"paramnet_{KTAG}_checkpoint.pt")
    final_model_path = os.path.join(OUT_DIR, f"paramnet_{KTAG}_final.pt")
    curves_path      = os.path.join(OUT_DIR, f"paramnet_{KTAG}_curves.json")
    metrics_path     = os.path.join(OUT_DIR, f"paramnet_{KTAG}_metrics.csv")
    summary_path     = os.path.join(OUT_DIR, f"paramnet_{KTAG}_summary.json")
    preds_path       = os.path.join(OUT_DIR, f"paramnet_{KTAG}_predictions.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Input convention: price channel divided by 100, starts at ~1.0; "
          f"squared log-returns / dt channel (~variance scale)")
    print(f"Architecture: CNN1D (Job 43/44's config), kernel_size="
          f"{args.kernel_size}, {args.num_conv_layers} dilated conv layers, "
          f"base_channels={args.base_channels}, pooling=avg-only, "
          f"dropout={args.dropout}")
    # Receptive field = how many days one output position sees (kernel 15 -> 883 of 1,007).
    receptive_field = 1 + (args.kernel_size - 1) * (2 ** args.num_conv_layers - 1)
    print(f"Receptive field: ~{receptive_field} days; window is {SEQ_LEN} days "
          f"-- RF is STILL SHORT of the full window at this kernel_size "
          f"(unlike at w0252/w0504, where k=9 already exceeded the window). "
          f"This is the regime where kernel widening genuinely extends NEW "
          f"coverage.")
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
    X_np = build_sequence_features(prices.copy(), price_scale_divisor=100.0)  # init-1
    del prices
    X = torch.from_numpy(X_np)
    del X_np
    assert tuple(X.shape[1:]) == (2, SEQ_LEN)
    print(f"Built (price, sqreturns/dt) sequence: X={tuple(X.shape)} "
          f"in {time.perf_counter()-t0:.1f}s")

    lo = torch.tensor([PARAM_BOUNDS[k][0] for k in PARAM_ORDER])
    hi = torch.tensor([PARAM_BOUNDS[k][1] for k in PARAM_ORDER])
    Y = (Y_raw - lo) / (hi - lo)

    tr_np, te_np = r_split_indices(N_ROWS, args.train_frac, seed=SEED)
    train_idx = torch.from_numpy(tr_np)
    test_idx  = torch.from_numpy(te_np)
    print(f"R-split: train={len(train_idx):,}  test={len(test_idx):,}")

    model = CNNParamNet(in_channels=2, base_channels=args.base_channels,
                        num_conv_layers=args.num_conv_layers,
                        kernel_size=args.kernel_size,
                        hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
                        dropout=args.dropout).to(device)
    print(f"Model: (2,{SEQ_LEN}) -> conv[{args.num_conv_layers}x"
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
