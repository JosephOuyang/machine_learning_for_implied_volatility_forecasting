#!/usr/bin/env python
# ============================================================================
# READ FIRST -- Job 30: the training data for every CNN (overview Section 7)
# Role:    About 3M Heston parameter sets drawn by Latin Hypercube Sampling; one simulated
#          1,008-day price path per set. 756/504/252-day datasets are prefixes of the SAME paths,
#          so window-length comparisons differ only in length.
# Changed vs Job 21 (first dataset): re-simulates paths whose price rounded to 0.0000 in the CSV.
# Labels:  the 5 true parameters (kappa, theta, xi, rho, v0), known exactly because simulated.
# Comments in this file were already present when the job ran; the READ FIRST block and KEY lines are new.
# ============================================================================
# =============================================================================
# WEEK 30 -- Training Set Generation: Time Series -> Heston Parameters
# FOUR window lengths (1008/756/504/252 days = 4/3/2/1 years), all sliced
# from ONE 1008-day simulation, with a retry-until-representable fix for
# the rounds-to-zero problem found in Week 21's data.
#
# ROOT CAUSE OF THE "NEGATIVE/ZERO PRICE" ISSUE (Week 21 data):
#   The Heston price update is S[t] = exp(log_S), which is mathematically
#   ALWAYS > 0 -- the simulation itself cannot produce a non-positive price.
#   The problem is the CSV format: prices are rounded to PRICE_DECIMALS=4
#   for file size. Over many days, an aggressive parameter draw (high xi,
#   extreme kappa/theta, strong negative rho) can legitimately push the
#   true price below 0.00005, which then rounds to the TEXT "0.0000" in
#   the file. Read back later, that's a literal stored zero, and
#   log(0) = -inf poisons any log-return computation downstream.
#   ~300 of 3,000,000 Week 21 rows (0.01%) were affected.
#
# WHY RETRYING (NOT DROPPING OR CLAMPING) IS THE RIGHT FIX:
#   LHS's job is to uniformly cover the 5-dim parameter hypervolume; it
#   says nothing about which specific noise sequence each parameter set
#   receives. Retrying keeps the parameter set FIXED and only redraws the
#   random shocks until the resulting path is representable at our
#   decimal precision. Parameter-space coverage is therefore untouched --
#   all 3,000,000 (kappa, theta, xi, rho, v0) combinations remain in the
#   dataset, including the extreme ones prone to near-zero excursions.
#   The only thing that changes for the ~300 affected rows is which noise
#   realization of that same parameter set got recorded.
#   Honest caveat: this does exclude the single most extreme noise tail
#   for those ~300 specific parameter sets (a path so extreme it rounds
#   to zero even on retry would eventually be excluded by the retry cap).
#   That's a small, fully localized effect -- and strictly less invasive
#   than clamping (which fabricates huge fake log-return spikes at the
#   clamped point) or dropping rows (which removes those parameter sets
#   from the training data entirely, undersampling that corner of the
#   hypervolume).
#
# RETRY MECHANISM (vectorized, resume-safe):
#   Because every output window is a PREFIX of the 1008-day master
#   simulation, checking only the master path for zero-rounding is
#   sufficient -- if the full 1008-day path never rounds to zero, none
#   of its 756/504/252-day prefixes can either. Per chunk: simulate all
#   rows at 1008 days, round to PRICE_DECIMALS, find rows with any zero
#   entry, and re-simulate ONLY that (tiny) bad subset with fresh random
#   draws from the same chunk-seeded RNG stream, up to MAX_RETRIES times.
#   This is deterministic given the chunk seed, so resuming an
#   unfinished chunk reproduces the identical retry outcome bit-for-bit.
#   A last-resort elementwise clamp (with a loud warning) exists only in
#   case MAX_RETRIES somehow isn't enough for a given row -- expected to
#   never fire in practice.
#
# Everything else matches Week 21: 3,000,000 LHS parameter sets, ONE path
# each, same Della Corte-derived bounds (rho in [-0.95, 0]), same fixed
# r/q, same output column format (param_set_id, path_id, kappa, theta,
# xi, rho, v0, S_0001...S_W).
#
# Outputs (written to OUTPUT_DIR):
#   week30_training_set_w1008.csv
#   week30_training_set_w0756.csv
#   week30_training_set_w0504.csv
#   week30_training_set_w0252.csv
#   week30_parameter_sets.csv   (shared by all four)
#
# Resume-safety: identical chunk/parts-file scheme to Week 21. If the job
# dies, resubmit -- chunks with all parts present are skipped; others are
# re-simulated (bit-identical, including retries) and only missing parts
# are (re)written.
# =============================================================================

import os
import glob
import time
import numpy as np
import pandas as pd
from scipy.stats import qmc

# =============================================================================
# CONFIG
# =============================================================================

SEED = 42

N_PARAM_SETS    = 3_000_000
N_PATHS_PER_SET = 1

# Four window lengths = 4/3/2/1 years (252 trading days/year), per
# Schafer's suggestion to try shorter, more regime-realistic series.
# All are prefixes of the WINDOW_MASTER (longest) simulation.
WINDOWS = [1008, 756, 504, 252]
WINDOW_MASTER = max(WINDOWS)
assert sorted(WINDOWS, reverse=True) == WINDOWS
assert all(w < WINDOW_MASTER for w in WINDOWS if w != WINDOW_MASTER)

S0 = 100.0
DT = 1.0 / 252.0

R_FIXED = 0.0163
Q_FIXED = 0.0162

PARAM_BOUNDS = {
    "kappa": (0.0,   2.0),
    "theta": (0.0,   0.5),
    "xi":    (0.0,   0.5),
    "rho":   (-0.95, 0.0),
    "v0":    (0.05,  0.5),
}
PARAM_ORDER = ["kappa", "theta", "xi", "rho", "v0"]

CHUNK_ROWS = 50_000
PRICE_DECIMALS = 4
PARAM_DECIMALS = 6
MAX_RETRIES = 25          # per-chunk cap on resimulation rounds for bad rows

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
PARTS_DIRS = {w: os.path.join(OUTPUT_DIR, f"parts_w{w:04d}") for w in WINDOWS}
FINAL_TRAIN_CSVS = {
    w: os.path.join(OUTPUT_DIR, f"week30_training_set_w{w:04d}.csv")
    for w in WINDOWS
}
FINAL_PARAMS_CSV = os.path.join(OUTPUT_DIR, "week30_parameter_sets.csv")


# =============================================================================
# STEP 1 -- LHS parameter-set sampling (identical to Week 21)
# =============================================================================

# KEY: uniform Latin Hypercube draws within PARAM_BOUNDS (why the variance-explained floor is (hi - lo) / sqrt(12)).
def sample_parameter_sets(n_sets: int, seed: int) -> pd.DataFrame:
    lo = np.array([PARAM_BOUNDS[k][0] for k in PARAM_ORDER])
    hi = np.array([PARAM_BOUNDS[k][1] for k in PARAM_ORDER])
    sampler = qmc.LatinHypercube(d=len(PARAM_ORDER), seed=seed)
    scaled = qmc.scale(sampler.random(n_sets), lo, hi)
    scaled[:, PARAM_ORDER.index("kappa")] = np.maximum(
        scaled[:, PARAM_ORDER.index("kappa")], 1e-3)
    scaled[:, PARAM_ORDER.index("xi")] = np.maximum(
        scaled[:, PARAM_ORDER.index("xi")], 1e-3)
    df = pd.DataFrame(scaled, columns=PARAM_ORDER)
    df.insert(0, "param_set_id", np.arange(n_sets))
    return df


# =============================================================================
# STEP 2 -- Vectorized Heston path simulation (full-truncation Euler),
# with a retry-until-representable wrapper.
# =============================================================================

# KEY: full-truncation Euler simulation of (log S, v), dt = 1/252, S0 = 100.
def simulate_chunk_raw(kappa, theta, xi, rho, v0, n_days, rng):
    """Simulate one path per row. Returns float64 (N, n_days), S[:,0]==S0.
    Mathematically always > 0 (log-space update); float64 throughout so
    the ONLY source of a non-positive stored value is decimal rounding
    at write time, handled by the wrapper below."""
    n_rows = len(kappa)
    sqrt_dt = np.sqrt(DT)
    sqrt_one_minus_rho2 = np.sqrt(np.maximum(1.0 - rho**2, 0.0))

    S = np.empty((n_rows, n_days), dtype=np.float64)
    S[:, 0] = S0
    log_S = np.full(n_rows, np.log(S0))
    v = v0.copy()

    for t in range(1, n_days):
        Z1 = rng.standard_normal(n_rows)
        Zi = rng.standard_normal(n_rows)
        Z2 = rho * Z1 + sqrt_one_minus_rho2 * Zi

        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)
        v = v + kappa * (theta - v_pos) * DT + xi * sqrt_v * sqrt_dt * Z2
        log_S = log_S + (R_FIXED - Q_FIXED - 0.5 * v_pos) * DT \
                      + sqrt_v * sqrt_dt * Z1
        S[:, t] = np.exp(log_S)

    return S


# KEY (vs Job 21): retry any path whose price would round to zero in the CSV.
def simulate_chunk_safe(kappa, theta, xi, rho, v0, n_days, rng,
                        max_retries=MAX_RETRIES):
    """simulate_chunk_raw, but guarantees no entry rounds to <= 0 at
    PRICE_DECIMALS by re-simulating (fresh noise, SAME parameters) any
    offending rows, up to max_retries times. Deterministic given rng
    state -> resume-safe. Returns (S, stats_dict)."""
    S = simulate_chunk_raw(kappa, theta, xi, rho, v0, n_days, rng)
    assert np.all(np.isfinite(S)) and np.all(S > 0), \
        "simulation produced a non-finite or non-positive raw price " \
        "(should be impossible for the log-space update)"

    rounded = np.round(S, PRICE_DECIMALS)
    bad = np.any(rounded <= 0.0, axis=1)
    n_bad_initial = int(bad.sum())

    attempts = 0
    while bad.any() and attempts < max_retries:
        attempts += 1
        idx = np.where(bad)[0]
        S_retry = simulate_chunk_raw(kappa[idx], theta[idx], xi[idx],
                                     rho[idx], v0[idx], n_days, rng)
        S[idx] = S_retry
        rounded[idx] = np.round(S_retry, PRICE_DECIMALS)
        bad = np.any(rounded <= 0.0, axis=1)

    n_unresolved = int(bad.sum())
    if n_unresolved > 0:
        print(f"WARNING: {n_unresolved} row(s) still rounded to <= 0 "
              f"after {max_retries} retries; clamping the offending "
              f"entries as a last resort (should be exceptionally rare).",
              flush=True)
        idx = np.where(bad)[0]
        sub = S[idx]
        elem_bad = np.round(sub, PRICE_DECIMALS) <= 0.0
        sub[elem_bad] = 10.0 ** (-PRICE_DECIMALS)   # smallest representable
        S[idx] = sub

    stats = {"n_bad_initial": n_bad_initial, "attempts_used": attempts,
             "n_unresolved": n_unresolved}
    return S, stats


# =============================================================================
# STEP 3 -- Chunked generation with per-window part files and resume
# =============================================================================

# Each shorter window is written as the first N days of the same 1,008-day path.
def write_part(S, window, set_ids, path_ids, p, price_cols_by_w, part_path):
    id_df = pd.DataFrame({"param_set_id": set_ids, "path_id": path_ids})
    lab_df = pd.DataFrame(p, columns=PARAM_ORDER).round(PARAM_DECIMALS)
    px_df = pd.DataFrame(np.round(S[:, :window], PRICE_DECIMALS),
                         columns=price_cols_by_w[window])
    chunk_df = pd.concat([id_df, lab_df, px_df], axis=1)
    tmp_path = part_path + ".tmp"
    chunk_df.to_csv(tmp_path, index=False)
    os.rename(tmp_path, part_path)


def main():
    t_start = time.time()
    for d in PARTS_DIRS.values():
        os.makedirs(d, exist_ok=True)

    n_rows_total = N_PARAM_SETS * N_PATHS_PER_SET
    n_chunks = int(np.ceil(n_rows_total / CHUNK_ROWS))
    price_cols_by_w = {w: [f"S_{i+1:04d}" for i in range(w)] for w in WINDOWS}

    print(f"{'='*70}")
    print(f"WEEK 30 TRAINING SET GENERATION -- FOUR WINDOW LENGTHS, "
          f"RETRY-SAFE")
    print(f"{'='*70}")
    print(f"Parameter sets : {N_PARAM_SETS:,}  (LHS, rho in "
          f"[{PARAM_BOUNDS['rho'][0]}, {PARAM_BOUNDS['rho'][1]}])")
    print(f"Paths per set  : {N_PATHS_PER_SET}")
    print(f"Total rows     : {n_rows_total:,} per dataset")
    print(f"Windows        : {WINDOWS} days "
          f"(= {[w//252 for w in WINDOWS]} years; all prefixes of "
          f"the {WINDOW_MASTER}-day master simulation)")
    print(f"Fixed r, q     : {R_FIXED}, {Q_FIXED}")
    print(f"Chunks         : {n_chunks} x {CHUNK_ROWS:,} rows")
    print(f"Max retries    : {MAX_RETRIES} per bad row, per chunk")
    print(f"Output dir     : {OUTPUT_DIR}")
    for w in WINDOWS:
        est_gb = n_rows_total * w * (PRICE_DECIMALS + 5) / 1e9
        print(f"Est. w{w:04d} CSV : ~{est_gb:.0f} GB")
    print(f"{'='*70}\n")

    params_df = sample_parameter_sets(N_PARAM_SETS, SEED)
    params_df.round(PARAM_DECIMALS).to_csv(FINAL_PARAMS_CSV, index=False)
    print(f"Saved parameter sets -> {FINAL_PARAMS_CSV}")
    param_values = params_df[PARAM_ORDER].values

    total_bad_initial = 0
    total_retried_chunks = 0
    total_unresolved = 0

    for c in range(n_chunks):
        part_paths = {
            w: os.path.join(PARTS_DIRS[w], f"train_part_{c:04d}.csv")
            for w in WINDOWS
        }
        missing = [w for w in WINDOWS if not os.path.exists(part_paths[w])]
        if not missing:
            print(f"[chunk {c+1:3d}/{n_chunks}] all parts exist -- skipping")
            continue

        row_lo = c * CHUNK_ROWS
        row_hi = min(row_lo + CHUNK_ROWS, n_rows_total)
        rows = np.arange(row_lo, row_hi)
        set_ids  = rows // N_PATHS_PER_SET
        path_ids = rows %  N_PATHS_PER_SET
        p = param_values[set_ids]
        kappa, theta, xi, rho, v0 = (p[:, j] for j in range(5))

        rng = np.random.default_rng(SEED + 1_000_003 * (c + 1))

        t0 = time.perf_counter()
        S, stats = simulate_chunk_safe(kappa, theta, xi, rho, v0,
                                       WINDOW_MASTER, rng)
        t_sim = time.perf_counter() - t0

        if stats["n_bad_initial"] > 0:
            total_bad_initial += stats["n_bad_initial"]
            total_retried_chunks += 1
            total_unresolved += stats["n_unresolved"]
            print(f"  [chunk {c+1}] {stats['n_bad_initial']} row(s) "
                  f"rounded to zero on first pass; resolved in "
                  f"{stats['attempts_used']} retry round(s) "
                  f"({stats['n_unresolved']} unresolved)", flush=True)

        assert np.all(np.isfinite(S)) and np.all(S > 0)

        t0 = time.perf_counter()
        for w in missing:
            write_part(S, w, set_ids, path_ids, p, price_cols_by_w,
                      part_paths[w])
        t_io = time.perf_counter() - t0

        elapsed = time.time() - t_start
        print(f"[chunk {c+1:3d}/{n_chunks}] rows {row_lo:,}-{row_hi-1:,}  "
              f"sim={t_sim:.1f}s  write={t_io:.1f}s "
              f"(wrote: {', '.join(f'w{w:04d}' for w in missing)})  "
              f"elapsed={elapsed/60:.1f}min", flush=True)

    for w in WINDOWS:
        part_paths = sorted(glob.glob(
            os.path.join(PARTS_DIRS[w], "train_part_*.csv")))
        assert len(part_paths) == n_chunks, (
            f"w{w:04d}: only {len(part_paths)}/{n_chunks} parts present -- "
            f"resubmit to finish")

        final_csv = FINAL_TRAIN_CSVS[w]
        print(f"\nConcatenating {n_chunks} parts -> {final_csv}")
        t0 = time.perf_counter()
        with open(final_csv, "w") as out:
            for i, pth in enumerate(part_paths):
                with open(pth, "r") as f:
                    if i == 0:
                        out.write(f.read())
                    else:
                        f.readline()
                        out.write(f.read())
        print(f"Concat done in {(time.perf_counter()-t0)/60:.1f} min")

    print(f"\n{'='*70}")
    print(f"COMPLETE")
    for w in WINDOWS:
        print(f"  w{w:04d} set : {FINAL_TRAIN_CSVS[w]}")
    print(f"  Parameter sets   : {FINAL_PARAMS_CSV}  (shared)")
    print(f"  Rows per dataset : {n_rows_total:,}")
    print(f"  Rows needing retry: {total_bad_initial:,}  "
          f"(across {total_retried_chunks} chunks); "
          f"unresolved after {MAX_RETRIES} retries: {total_unresolved}")
    print(f"  Total time       : {(time.time()-t_start)/3600:.2f} hr")
    print(f"  (parts_w*/ can be deleted once the final CSVs are verified)")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
