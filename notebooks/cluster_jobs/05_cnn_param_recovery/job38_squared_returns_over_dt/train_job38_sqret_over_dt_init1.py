#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 38: the input change that mattered most for the dense network (Section 7)
# Model:   dense network  input -> 256 -> 6 (bottleneck) -> 256 -> 5 parameters.
# Input:   one flat vector [price path scaled to start at 1, squared log returns / dt].
# Changed vs Jobs 33-34: squared returns are divided by dt = 1/252, an annualized daily variance
#          on the same scale as v0 and theta. Same information, but the network can now 'hear' it.
# Result:  real, consistent gain, mainly theta and v0 (see JOB_INDEX.md; twin Job 37 = raw price scale).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
Job 38: Price + (squared-log-returns / dt) features, init-1 scale,
ORIGINAL simple architecture, on the Job 30 shorter-window datasets.
Twin of Job 37 -- IDENTICAL except the price half is divided by 100.

FEATURE CHANGE from Jobs 33/34: the squared-log-returns block is now
rescaled by dividing by dt = 1/252:
    r_t = ln(S_t / S_{t-1})
    input = [S_1 ... S_W,  r_1^2/dt ... r_{W-1}^2/dt]   (input_dim = 2W-1)
r_t^2/dt is the standard realized-variance estimator (r_t^2 ~ v_t * dt,
so r_t^2/dt ~ v_t), which lands this block at ~O(0.05-0.5) -- the same
order of magnitude as v0/theta themselves -- instead of its raw ~1e-4
magnitude. This fixes a scale mismatch: raw squared returns were 3-6
orders of magnitude smaller than the price block, so a dense first layer
could barely "hear" that half of the input. Dividing by dt is a lossless,
invertible rescaling (same information as Job 33/34's feature) -- only
the magnitude the network sees changes. Standard realized-variance
methodology; identically computable on real market data (dt is a
calendar constant, not simulation-specific).

SCALE NOTE: r_t is a ratio of consecutive prices, so it (and r_t^2/dt)
is scale-invariant regardless of the price convention. The init-100/
init-1 split (this job vs Job 37) applies ONLY to the price half --
the rescaled-squared-returns half is IDENTICAL between the two.

ARCHITECTURE: the ORIGINAL simple shape (Jobs 23/24/28/33/34), NOT the
Job 31/32/35/36 deep variant:
    input(2W-1) -> hidden(256) -> latent(6) -> hidden(256) -> output(5)
ReLU + Dropout(0.1) after each hidden layer; latent and output LINEAR.
Xavier-normal init, zero biases.

SAFETY NOTE: input_dim (2W-1) is UNCHANGED from Jobs 33/34, so a Job
33/34 checkpoint would load into this network with NO shape error --
but with badly mismatched feature scaling, silently. The resume guard
below checks a NEW feature_set stamp ("price_and_sqreturns_over_dt") to
close this silent-failure risk explicitly.

DATA: Job 30's shorter-window datasets -- week30_training_set_w0252.csv
/ w0504.csv (--window 252 or 504).

CONTROLLED (identical across Jobs 31-38): seed 42, 200 epochs, batch
2048, lr 1e-3, 70/30 R-split, label min-max scaling by the Job 21/30
sampling bounds, Adam optimizer, per-epoch checkpointing.

Outputs (all written to OUT_DIR, same set as Jobs 33/34): paramnet_w{W}_
final.pt, _checkpoint.pt, _curves.json, _metrics.csv, _summary.json,
_predictions.csv, features_w{W}.npy / labels_w{W}.npy (RAW-price caches,
shared with Jobs 31-36 -- the price+sqreturns/dt feature is derived
fresh on every load).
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
# KEY: dt used to rescale squared returns below.
DT = 1.0 / 252.0            # MUST match Job 21/30's simulation dt
DATA_DIR = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/30"
OUT_DIR  = "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/38"
# Raw-price caches are shared across every Job 30-derived training job.
CACHE_FALLBACK_DIRS = [
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/31",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/32",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/33",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/34",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/35",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/36",
    "/home/export/calebouy/ondemand/data/sys/myjobs/projects/default/37",
]

INPUT_TRANSFORM = "s_div_100_start_1"              # scale convention (price half only)
FEATURE_SET = "price_and_sqreturns_over_dt"        # NEW stamp -- distinct from Jobs 33-36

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
# Network: ORIGINAL simple shape (1 hidden layer of 256 per side),
# with dropout after each ReLU.
# ------------------------------------------------------------------------
class ParamNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, latent_dim=6, out_dim=OUT_DIM,
                dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),   # linear latent (as in AE)
        )
        self.head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),      # linear output
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z), z

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def ensure_npy_cache(window, csv_path, feat_path, lab_path):
    if os.path.exists(feat_path) and os.path.exists(lab_path):
        print(f"Using cached {feat_path} and {lab_path}")
        return
    print(f"Converting {csv_path} -> npy (one-time)...")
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


def build_features(prices, price_scale_divisor):
    """prices: (N, W) raw float32. Returns (N, 2W-1) float32:
    [price_half (scaled), squared_log_returns / dt (~v_t magnitude)].
    Intermediates freed promptly (lesson from the Job 33/34 OOM)."""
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
    # KEY (vs Jobs 33-34): r_t^2 / dt instead of r_t^2 (raw r_t^2 is ~1e-4, far below the price values).
    sq_rets_over_dt = (rets * rets / DT).astype(np.float32)   # ~ v_t scale
    del rets

    price_half = (prices / price_scale_divisor).astype(np.float32)
    # Dense input: price path and variance path concatenated into one vector (length 2W - 1).
    X = np.concatenate([price_half, sq_rets_over_dt], axis=1).astype(np.float32)
    del price_half, sq_rets_over_dt
    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, required=True, choices=[252, 504])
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
    INPUT_DIM = 2 * W - 1

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path  = os.path.join(DATA_DIR, f"week30_training_set_{TAG}.csv")
    feat_path = os.path.join(OUT_DIR, f"features_{TAG}.npy")
    lab_path  = os.path.join(OUT_DIR, f"labels_{TAG}.npy")
    for fb in CACHE_FALLBACK_DIRS:
        fbf = os.path.join(fb, f"features_{TAG}.npy")
        fbl = os.path.join(fb, f"labels_{TAG}.npy")
        if not (os.path.exists(feat_path) and os.path.exists(lab_path)) \
                and os.path.exists(fbf) and os.path.exists(fbl):
            print(f"Reusing raw-price caches from {fb}")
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
    print(f"Input convention: price half divided by 100, starts at 1.0; "
          f"squared log-returns / dt appended (~variance scale, "
          f"scale-invariant to price convention)")
    print(f"Architecture: ORIGINAL simple shape, hidden_dim={args.hidden_dim}, "
          f"dropout={args.dropout}")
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
    X_np = build_features(prices.copy(), price_scale_divisor=100.0)  # init-1
    del prices
    X = torch.from_numpy(X_np)
    del X_np
    assert X.shape[1] == INPUT_DIM
    print(f"Built price+(sqreturns/dt) features: X={tuple(X.shape)} "
          f"in {time.perf_counter()-t0:.1f}s  "
          f"(sqreturns/dt block sample stats: mean={X[:,W:].mean():.4f}, "
          f"std={X[:,W:].std():.4f})")

    lo = torch.tensor([PARAM_BOUNDS[k][0] for k in PARAM_ORDER])
    hi = torch.tensor([PARAM_BOUNDS[k][1] for k in PARAM_ORDER])
    # Labels scaled to [0, 1] by the sampling bounds, so a network that learned nothing has MSE 1/12.
    Y = (Y_raw - lo) / (hi - lo)

    # 70/30 random split of parameter sets into train and test.
    tr_np, te_np = r_split_indices(N_ROWS, args.train_frac, seed=SEED)
    train_idx = torch.from_numpy(tr_np)
    test_idx  = torch.from_numpy(te_np)
    print(f"R-split: train={len(train_idx):,}  test={len(test_idx):,}")

    model = ParamNet(input_dim=INPUT_DIM, hidden_dim=args.hidden_dim,
                     latent_dim=args.latent_dim, dropout=args.dropout).to(device)
    print(f"Model: {INPUT_DIM} -> {args.hidden_dim} -> {args.latent_dim} -> "
          f"{args.hidden_dim} -> {OUT_DIM}  (dropout={args.dropout})  "
          f"({model.count_params():,} params)")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(SEED)

    start_epoch = 1
    train_curve, test_curve = [], []
    cumulative_seconds = 0.0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("input_transform") != INPUT_TRANSFORM or \
                ckpt.get("feature_set") != FEATURE_SET:
            raise SystemExit(
                f"{ckpt_path} was written with input_transform="
                f"{ckpt.get('input_transform')!r}, feature_set="
                f"{ckpt.get('feature_set')!r}, which does not match this "
                f"job's ({INPUT_TRANSFORM!r}, {FEATURE_SET!r}). NOTE: "
                f"input_dim alone would NOT have caught this mismatch -- "
                f"Jobs 33-36 share the same 2W-1 dimension. Move the "
                f"checkpoint aside and resubmit.")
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
            train_mse = eval_mse(model, X, Y, train_idx, device, 8192)
            test_mse  = eval_mse(model, X, Y, test_idx, device, 8192)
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
                "hidden_dim": args.hidden_dim,
                "latent_dim": args.latent_dim,
                "dropout": args.dropout,
                "input_dim": INPUT_DIM,
                "input_transform": INPUT_TRANSFORM,
                "feature_set": FEATURE_SET,
            }, tmp)
            os.rename(tmp, ckpt_path)
            pd.DataFrame({"epoch": range(1, len(train_curve) + 1),
                          "train_mse": train_curve,
                          "test_mse": test_curve}).to_csv(metrics_path,
                                                          index=False)

    torch.save({
        "model_state": model.state_dict(),
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "dropout": args.dropout,
        "input_dim": INPUT_DIM,
        "out_dim": OUT_DIM,
        "param_order": PARAM_ORDER,
        "param_bounds": PARAM_BOUNDS,
        "input_transform": INPUT_TRANSFORM,
        "feature_set": FEATURE_SET,
        "label_transform": "minmax_by_param_bounds",
    }, final_model_path)

    with open(curves_path, "w") as f:
        json.dump({"train_mse_by_epoch": train_curve,
                   "test_mse_by_epoch": test_curve}, f, indent=2)

    pred_scaled = torch.from_numpy(predict(model, X, test_idx, device, 8192))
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
        "input_dim": INPUT_DIM,
        "input_transform": INPUT_TRANSFORM,
        "feature_set": FEATURE_SET,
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
