#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 54: turns Job 50's CNN into forecasting features (Section 7, 'Deployment')
# For each real trading day: take the previous 1,008 S&P 100 closes, build the same 2 channels as
# in training, run the CNN, and keep the 6-node BOTTLENECK (cnn_z0 .. cnn_z5), not the 5 parameter
# estimates. Output: amer_with_cnn_features.csv (the option panel plus 6 columns, same for every
# option on a day). Used by every ablation in folders 06 and 07.
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
Job 54: Deploy the trained CNN (Job 50, kernel_size=15, 2-channel
price+sqreturns/dt, avg-pool-only, w1008, the selected best config --
mean_VE 57.7%, simplest to deploy of every architecture tried) on the
real S&P 100 underlying price series and the Jiang amer_with_labels.csv
dataset, following the exact same design pattern as Job 19's autoencoder
deployment script.

For each unique trading day in amer_with_labels.csv:
  1. Locate that day in the real S&P 100 underlying closing-price series.
  2. Pull the trailing 1008-day window of REAL closes ending at (and
     including) that day.
  3. Rescale the window to start at 1.0 (win / win[0]) -- matches the
     deployment convention established in Job 47/50's docstrings: real
     data has no synthetic S0=100 to divide by, so the window's OWN
     first price is the correct divisor.
  4. Compute the same r_t^2/dt channel used in training (r_t = ln(S_t/
     S_{t-1}), dt=1/252 -- MUST match the training simulation's dt).
  5. Feed the resulting (2, 1007) tensor through the trained CNN's
     encode() method -- NOT the final 5-parameter output -- to get the
     6-dim bottleneck.
  6. Assign those 6 numbers to EVERY row (calls AND puts) for that day
     -- a market-level feature, unlike Job 19's separate call/put
     autoencoders, since there's only one underlying price series.

Days with fewer than 1008 real trading days of history before them are
left NaN (flagged via a diagnostics CSV), same convention as Job 19's
min_quotes_for_interp skip logic.

INPUT PATHS ARE CLI ARGUMENTS, NOT HARDCODED -- same design as Job 19
(--jiang_csv). This job never assumes a specific data directory; the
real paths are supplied by submit.sh at launch time.

Output: amer_with_cnn_features.csv (the original amer_with_labels.csv
plus 6 new columns cnn_z0..cnn_z5), a per-day diagnostics CSV, and a
summary JSON -- read directly by Job 55's HestonFeature Seq training.
"""

import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DT = 1.0 / 252.0   # MUST match Job 21/30's simulation dt -- same constant
                   # used throughout the whole CNN training pipeline


# ------------------------------------------------------------------------
# EXACT copy of Job 50's architecture (avg-pool-only, kernel_size
# reconstructed from the checkpoint, not hardcoded, so this loader stays
# correct even if a different arm's checkpoint is pointed at later).
# ------------------------------------------------------------------------
class CNNParamNet(nn.Module):
    def __init__(self, in_channels=2, base_channels=32, num_conv_layers=6,
                kernel_size=15, hidden_dim=256, latent_dim=6, out_dim=5,
                dropout=0.1):
        super().__init__()
        conv_blocks = []
        in_ch = in_channels
        for i in range(num_conv_layers):
            dilation = 2 ** i
            padding = dilation * (kernel_size - 1) // 2
            conv_blocks += [
                nn.Conv1d(in_ch, base_channels, kernel_size,
                         padding=padding, dilation=dilation),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_ch = base_channels
        self.conv = nn.Sequential(*conv_blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.to_latent = nn.Linear(base_channels, latent_dim)
        self.head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def encode(self, x):
        """x: (batch, 2, L). Returns the 6-dim latent (deployment feature)."""
        h = self.conv(x)
        h = self.pool(h).squeeze(-1)
        return self.to_latent(h)

    def forward(self, x):
        z = self.encode(x)
        return self.head(z), z


# Rebuilds Job 50's CNN from its checkpoint; refuses a checkpoint whose stamps do not match.
def load_trained_cnn(final_pt_path, device):
    """Reconstructs the architecture from the checkpoint's OWN saved
    hyperparameters (not hardcoded) and verifies it's the expected
    price+sqreturns/dt, avg-pool, init-1 model before returning it --
    a wrong checkpoint here would silently produce garbage features."""
    ckpt = torch.load(final_pt_path, map_location=device, weights_only=False)

    expected = {
        "arch": "cnn1d",
        "pooling": "avg_only",
        "feature_set": "price_and_sqreturns_over_dt",
        "input_transform": "s_div_100_start_1",
    }
    mismatches = {k: (ckpt.get(k), v) for k, v in expected.items()
                 if ckpt.get(k) != v}
    if mismatches:
        raise SystemExit(
            f"{final_pt_path} does not match the expected deployment "
            f"model's stamps. Mismatches (found, expected): {mismatches}. "
            f"This checkpoint may be from a different job (e.g. the RV-"
            f"feature jobs, which use 5 input channels and would silently "
            f"produce wrong-shaped features here). Point --cnn_model_pt "
            f"at Job 50's paramnet_w1008_k15_final.pt.")

    model = CNNParamNet(
        in_channels=2,
        base_channels=ckpt["base_channels"],
        num_conv_layers=ckpt["num_conv_layers"],
        kernel_size=ckpt["kernel_size"],
        hidden_dim=ckpt["hidden_dim"],
        latent_dim=ckpt["latent_dim"],
        out_dim=len(ckpt["param_order"]),
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded CNN: kernel_size={ckpt['kernel_size']}, "
          f"num_conv_layers={ckpt['num_conv_layers']}, "
          f"latent_dim={ckpt['latent_dim']}, "
          f"expects window length {ckpt['seq_len']+1} days "
          f"(seq_len={ckpt['seq_len']})")
    return model, ckpt["seq_len"] + 1   # +1: seq_len is W-1 (returns length)


def find_price_and_date_columns(df):
    """Robustly identify the date/price columns in the underlying CSV
    without assuming an exact schema (CRSP-style, yfinance-style, etc.
    all use different conventions)."""
    date_candidates = ["date", "Date", "DATE"]
    price_candidates = ["close", "Close", "CLOSE", "PRC", "price", "Price",
                        "Adj Close", "adj_close"]
    date_col = next((c for c in date_candidates if c in df.columns), None)
    price_col = next((c for c in price_candidates if c in df.columns), None)
    if date_col is None or price_col is None:
        raise SystemExit(
            f"Could not auto-detect date/price columns in the underlying "
            f"CSV. Columns found: {list(df.columns)}. Pass --date_col and "
            f"--price_col explicitly.")
    return date_col, price_col


# KEY: real-data version of the training inputs. Price is divided by the window's own first close, so it starts at 1 as in training.
def build_window_features(closes_window):
    """closes_window: (W,) float64 array of REAL trailing closes, most
    recent last. Returns (2, W-1) float32, matching training's exact
    construction: channel 0 = price[1:] rescaled by the window's OWN
    first price (real data has no synthetic S0=100 to divide by);
    channel 1 = r_t^2/dt."""
    closes_window = np.asarray(closes_window, dtype=np.float64)
    assert np.all(closes_window > 0), "non-positive price in real data window"

    logp = np.log(closes_window)
    rets = np.diff(logp)                          # (W-1,)
    daily_var = (rets * rets / DT).astype(np.float32)

    price0 = closes_window[0]                      # window's own start
    price_aligned = (closes_window[1:] / price0).astype(np.float32)

    X = np.stack([price_aligned, daily_var], axis=0)   # (2, W-1)
    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jiang_csv", type=str, required=True,
                        help="Path to amer_with_labels.csv")
    parser.add_argument("--underlying_csv", type=str, required=True,
                        help="Path to sp100_underlying_17y_before_..."
                             "..._to_20230831.csv")
    parser.add_argument("--cnn_model_pt", type=str, required=True,
                        help="Path to Job 50's paramnet_w1008_k15_final.pt")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--date_col", type=str, default=None,
                        help="Override auto-detected date column name "
                             "in the underlying CSV")
    parser.add_argument("--price_col", type=str, default=None,
                        help="Override auto-detected price column name "
                             "in the underlying CSV")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, window_len = load_trained_cnn(args.cnn_model_pt, device)

    print(f"Loading underlying prices from {args.underlying_csv} ...")
    und = pd.read_csv(args.underlying_csv)
    date_col = args.date_col or find_price_and_date_columns(und)[0]
    price_col = args.price_col or find_price_and_date_columns(und)[1]
    print(f"Underlying CSV: date_col={date_col!r}, price_col={price_col!r}")
    und[date_col] = pd.to_datetime(und[date_col])
    und = und.sort_values(date_col).reset_index(drop=True)
    und_dates = und[date_col].to_numpy()
    und_closes = und[price_col].to_numpy(dtype=np.float64)
    date_to_idx = {d: i for i, d in enumerate(und_dates)}
    print(f"Loaded {len(und):,} underlying price rows "
          f"({und_dates[0]} to {und_dates[-1]})")

    print(f"Loading {args.jiang_csv} ...")
    t0 = time.perf_counter()
    df = pd.read_csv(args.jiang_csv, parse_dates=["date", "exdate"])
    print(f"Loaded {len(df):,} rows in {time.perf_counter()-t0:.1f}s")

    z_cols = [f"cnn_z{i}" for i in range(model.to_latent.out_features)]
    for c in z_cols:
        df[c] = np.nan

    dates = sorted(df["date"].unique())
    print(f"Processing {len(dates)} unique trading days "
          f"(window length required: {window_len} days)...")

    # Batch every valid day's window into one tensor -> ONE forward pass,
    # rather than looping the (tiny) model call per day.
    valid_dates, windows = [], []
    diag_rows = []
    for d in dates:
        d_ts = pd.Timestamp(d)
        idx = date_to_idx.get(d_ts)
        if idx is None:
            diag_rows.append({"date": d, "skipped": True,
                              "reason": "date_not_in_underlying_series"})
            continue
        # Days without 1,008 days of history get no features (dropped downstream).
        if idx + 1 < window_len:
            diag_rows.append({"date": d, "skipped": True,
                              "reason": f"insufficient_history "
                                        f"(have {idx+1}, need {window_len})"})
            continue
        closes_window = und_closes[idx - window_len + 1: idx + 1]
        windows.append(build_window_features(closes_window))
        valid_dates.append(d)
        diag_rows.append({"date": d, "skipped": False, "reason": None})

    n_valid = len(valid_dates)
    print(f"{n_valid}/{len(dates)} days have sufficient history "
          f"({len(dates) - n_valid} skipped)")

    if n_valid > 0:
        X = torch.from_numpy(np.stack(windows, axis=0))   # (n_valid, 2, W-1)
        with torch.no_grad():
            # KEY: encode() returns the 6-node bottleneck, not the 5 parameter estimates.
            Z = model.encode(X.to(device)).cpu().numpy()  # (n_valid, 6)
        for d, z in zip(valid_dates, Z):
            # The same 6 numbers go on every option (call and put) of that day.
            df.loc[df["date"] == d, z_cols] = z

    out_csv = os.path.join(args.out_dir, "amer_with_cnn_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

    diag_df = pd.DataFrame(diag_rows)
    diag_csv = os.path.join(args.out_dir, "cnn_deployment_diagnostics.csv")
    diag_df.to_csv(diag_csv, index=False)
    print(f"Saved: {diag_csv}")

    summary = {
        "n_unique_trading_days": len(dates),
        "n_days_with_features": n_valid,
        "n_days_skipped": len(dates) - n_valid,
        "pct_skipped": (len(dates) - n_valid) / len(dates) * 100 if dates else 0,
        "window_length_days": window_len,
        "latent_dim": model.to_latent.out_features,
        "cnn_model_pt": args.cnn_model_pt,
    }
    with open(os.path.join(args.out_dir, "deployment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
