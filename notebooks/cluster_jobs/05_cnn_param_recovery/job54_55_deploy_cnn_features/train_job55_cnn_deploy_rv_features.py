#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 55: same as Job 54, for Job 51's 5-channel CNN
# Changed vs Job 54: rebuilds all 5 channels from real closes and pulls 59 extra days so the window
# is still 948 days after the RV60 trim, exactly as in training. Output: amer_with_cnn_rv_features.csv
# (columns cnn_rv_z0 .. cnn_rv_z5).
# The long design note below was written when the job ran. Code unchanged; only # comments added.
# ============================================================================
"""
Job 55: same deployment pipeline as Job 54, but using Job 51's trained
CNN (5 channels: price, daily variance, RV5, RV60, derivative-of-gap;
kernel_size=15; TRIMMED 948-day exposed window) instead of Job 50's
plain 2-channel model.

KEY DIFFERENCE FROM JOB 54 -- raw pull length is NOT seq_len+1 here:
Job 51's training-time build_sequence_features pulls a full 1008-day
window, computes all 5 channels over the resulting 1007-day return
series, THEN DISCARDS the first 59 positions before exposing a
5x948 tensor to the network (seq_len=948 in its checkpoint). So
deployment must ALSO pull 1008 raw days -- not 948 -- and apply the
identical trim, not just pull 948 days directly. The correct raw pull
length is derived from the checkpoint:
    RAW_WINDOW = seq_len + RV_LONG_WINDOW = 948 + 60 = 1008
(not hardcoded, so this stays correct if pointed at a different
RV-augmented checkpoint with a different seq_len later).

FOR REAL DATA THIS TRIM COSTS NOTHING (unlike training, which was
capped at exactly 1008 simulated days): real market history extends
arbitrarily further back, so pulling 1008 raw days and discarding the
first 59 (post-computation) reproduces training's EXACT true-window
construction with zero approximation -- not even the expanding-window
fallback training's own helper function is capable of. Every value
exposed to the network here is a genuine full-window statistic.

Otherwise identical to Job 54: for each unique trading day in
amer_with_labels.csv, pulls the required trailing real S&P 100 close
window, builds the model's exact input construction, runs encode() to
get the 6-dim bottleneck, and broadcasts those 6 numbers onto every
row (call and put alike) for that day.

Output: amer_with_cnn_rv_features.csv (amer_with_labels.csv + 6 new
cnn_rv_z0..cnn_rv_z5 columns) -- a SEPARATE file from Job 54's output,
so both feature sets can be evaluated independently or compared in the
with/without ablation.
"""

import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DT = 1.0 / 252.0             # MUST match training's simulation dt
# KEY (vs Job 54): same RV windows as Job 51's training.
RV_SHORT_WINDOW = 5          # MUST match Job 51's training-time constant
RV_LONG_WINDOW = 60          # MUST match Job 51's training-time constant


# ------------------------------------------------------------------------
# EXACT copy of Job 51's architecture. in_channels read from the
# checkpoint (5 for this model), not hardcoded.
# ------------------------------------------------------------------------
class CNNParamNet(nn.Module):
    def __init__(self, in_channels=5, base_channels=32, num_conv_layers=6,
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
        h = self.conv(x)
        h = self.pool(h).squeeze(-1)
        return self.to_latent(h)

    def forward(self, x):
        z = self.encode(x)
        return self.head(z), z


def rolling_mean_expanding_start(v, k):
    """v: (L,) float32 (single real series, not batched). Returns (L,)
    float32: trailing k-length rolling mean, expanding for the first
    k-1 positions, true window from position k onward. Identical logic
    to Job 51's training-time helper (there operating on a batch;
    here on one real series)."""
    L = v.shape[0]
    csum0 = np.zeros(L + 1, dtype=np.float64)
    np.cumsum(v, out=csum0[1:])
    out = np.empty(L, dtype=np.float32)
    if k >= L:
        for t in range(1, L + 1):
            out[t - 1] = csum0[t] / t
    else:
        for t in range(1, k):
            out[t - 1] = csum0[t] / t
        out[k - 1:] = (csum0[k:] - csum0[:L - k + 1]) / k
    return out


# KEY: the 5 training channels rebuilt from one real window, then the first 59 days trimmed.
def build_window_features(closes_window):
    """closes_window: (RAW_WINDOW,) float64, most recent last. Returns
    (5, RAW_WINDOW-1-TRIM) float32 -- IDENTICAL construction to Job 51's
    training-time build_sequence_features, applied to one real window:
    channel 0 = price (trimmed, scaled by window's own first price);
    channel 1 = r_t^2/dt (trimmed);
    channel 2 = RV_short (5-day, TRUE window throughout the trimmed span);
    channel 3 = RV_long (60-day, TRUE window throughout the trimmed span);
    channel 4 = derivative of (RV_short - RV_long), all true differences."""
    closes_window = np.asarray(closes_window, dtype=np.float64)
    assert np.all(closes_window > 0)

    logp = np.log(closes_window)
    rets = np.diff(logp)
    daily_var_full = (rets * rets / DT).astype(np.float32)   # (W-1,)

    rv_short_full = rolling_mean_expanding_start(daily_var_full, RV_SHORT_WINDOW)
    rv_long_full = rolling_mean_expanding_start(daily_var_full, RV_LONG_WINDOW)

    TRIM = RV_LONG_WINDOW - 1   # 59 -- matches Job 51 exactly
    price0 = closes_window[0]
    price_aligned = (closes_window[1:] / price0).astype(np.float32)[TRIM:]
    daily_var = daily_var_full[TRIM:]
    rv_short = rv_short_full[TRIM:]
    rv_long = rv_long_full[TRIM:]

    gap = rv_short - rv_long
    deriv = np.zeros_like(gap)
    deriv[1:] = gap[1:] - gap[:-1]
    deriv[0] = 0.0

    X = np.stack([price_aligned, daily_var, rv_short, rv_long, deriv], axis=0)
    return X   # (5, RAW_WINDOW-1-TRIM)


def load_trained_cnn(final_pt_path, device):
    ckpt = torch.load(final_pt_path, map_location=device, weights_only=False)

    expected = {
        "arch": "cnn1d",
        "pooling": "avg_only",
        "feature_set": "price_sqret_rv5_rv60_derivgap_over_dt",   # Job 51's TRIMMED stamp
        "input_transform": "s_div_100_start_1",
    }
    mismatches = {k: (ckpt.get(k), v) for k, v in expected.items()
                 if ckpt.get(k) != v}
    if mismatches:
        raise SystemExit(
            f"{final_pt_path} does not match the expected Job 51 stamps. "
            f"Mismatches (found, expected): {mismatches}. This checkpoint "
            f"may be Job 50's (2 channels), Job 53's (untrimmed, "
            f"feature_set ends in '_untrimmed'), or some other job's -- "
            f"any of those would produce silently wrong features here. "
            f"Point --cnn_model_pt at Job 51's paramnet_w1008_final.pt.")

    in_channels = ckpt.get("in_channels", 5)
    model = CNNParamNet(
        in_channels=in_channels,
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

    seq_len = ckpt["seq_len"]                    # 948, the EXPOSED length
    # Raw window = 948 + 60 days, so 948 remain after the trim.
    raw_window = seq_len + RV_LONG_WINDOW         # 1008, the RAW pull length
    print(f"Loaded CNN: kernel_size={ckpt['kernel_size']}, "
          f"in_channels={in_channels}, seq_len(exposed)={seq_len}, "
          f"raw_window(real days to pull)={raw_window}")
    return model, raw_window


def find_price_and_date_columns(df):
    date_candidates = ["date", "Date", "DATE"]
    price_candidates = ["close", "Close", "CLOSE", "PRC", "price", "Price",
                        "Adj Close", "adj_close"]
    date_col = next((c for c in date_candidates if c in df.columns), None)
    price_col = next((c for c in price_candidates if c in df.columns), None)
    if date_col is None or price_col is None:
        raise SystemExit(
            f"Could not auto-detect date/price columns. Columns found: "
            f"{list(df.columns)}. Pass --date_col and --price_col explicitly.")
    return date_col, price_col


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jiang_csv", type=str, required=True)
    parser.add_argument("--underlying_csv", type=str, required=True)
    parser.add_argument("--cnn_model_pt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--date_col", type=str, default=None)
    parser.add_argument("--price_col", type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, raw_window = load_trained_cnn(args.cnn_model_pt, device)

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

    z_cols = [f"cnn_rv_z{i}" for i in range(model.to_latent.out_features)]
    for c in z_cols:
        df[c] = np.nan

    dates = sorted(df["date"].unique())
    print(f"Processing {len(dates)} unique trading days "
          f"(raw window required: {raw_window} real days)...")

    valid_dates, windows = [], []
    diag_rows = []
    for d in dates:
        d_ts = pd.Timestamp(d)
        idx = date_to_idx.get(d_ts)
        if idx is None:
            diag_rows.append({"date": d, "skipped": True,
                              "reason": "date_not_in_underlying_series"})
            continue
        if idx + 1 < raw_window:
            diag_rows.append({"date": d, "skipped": True,
                              "reason": f"insufficient_history "
                                        f"(have {idx+1}, need {raw_window})"})
            continue
        closes_window = und_closes[idx - raw_window + 1: idx + 1]
        windows.append(build_window_features(closes_window))
        valid_dates.append(d)
        diag_rows.append({"date": d, "skipped": False, "reason": None})

    n_valid = len(valid_dates)
    print(f"{n_valid}/{len(dates)} days have sufficient history "
          f"({len(dates) - n_valid} skipped)")

    if n_valid > 0:
        X = torch.from_numpy(np.stack(windows, axis=0))   # (n_valid, 5, 948)
        with torch.no_grad():
            # Keep the 6-node bottleneck, as in Job 54.
            Z = model.encode(X.to(device)).cpu().numpy()
        for d, z in zip(valid_dates, Z):
            df.loc[df["date"] == d, z_cols] = z

    out_csv = os.path.join(args.out_dir, "amer_with_cnn_rv_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

    diag_df = pd.DataFrame(diag_rows)
    diag_csv = os.path.join(args.out_dir, "cnn_rv_deployment_diagnostics.csv")
    diag_df.to_csv(diag_csv, index=False)
    print(f"Saved: {diag_csv}")

    summary = {
        "n_unique_trading_days": len(dates),
        "n_days_with_features": n_valid,
        "n_days_skipped": len(dates) - n_valid,
        "pct_skipped": (len(dates) - n_valid) / len(dates) * 100 if dates else 0,
        "raw_window_days": raw_window,
        "exposed_seq_len": raw_window - RV_LONG_WINDOW,
        "latent_dim": model.to_latent.out_features,
        "cnn_model_pt": args.cnn_model_pt,
    }
    with open(os.path.join(args.out_dir, "deployment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
