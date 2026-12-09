"""
Held-out testing for the ReFIT decoder.

Mirrors held_out_test.py, sharing its data loading and preprocessing, so the
standard and ReFIT results are computed the same way except where stated:

  - Training pool : trials 1-15 (baseline and decoder trials)
  - Labels        : ReFIT-adjusted cursor position (apply_refit_logic), applied to
                    all 15 trials by default, as in the real experiment
  - Folds         : each of the 10 baseline trials (1-5, 7, 9, 11, 13, 15) is held
                    out in turn; train on the other 14 trials
  - Ground truth  : the unmodified cursor position of the held-out trial
  - Score         : Pearson r per axis, averaged

Returns 10 correlation values per participant.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.linear_model import Ridge

from src.held_out_test import (
    CONFIG,
    detect_trials,
    get_trained_parts,
    get_column_mask,
    convert_global_to_pelvis_centric,
    preprocess_inputs,
    preprocess_outputs,
    safe_corr,
    print_results_dict,
)


# ============================================================
# CONFIG
# ============================================================

ALL_TRIALS      = list(range(1, 16))                   # 1-15
BASELINE_TRIALS = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15]
DECODER_TRIALS  = [6, 8, 10, 12, 14]

# [CHECK] apply_refit_logic assumes these columns are
# [CursorX, CursorY, TargetX, TargetY, TargetR, Speed, TimeToPop]
Y_TASK_START = 134
Y_TASK_END   = 141

# Fixed to match the real experiment
REFIT_PARAMS = {
    "distance_threshold": 50.0,
    "latency_ms":         100,
    "spawn_delay_ms":     100,
    "sampling_rate_hz":   60,
    "intention_alpha":    0.5,
    "smoothing_factor":   0.3,
    "snap_enabled":       False,
}


# ============================================================
# REFIT LOGIC  (copied verbatim from the experiment code)
# ============================================================

def apply_refit_logic(X, Y, trial_ids,
                      distance_threshold=50.0,
                      latency_ms=100,
                      spawn_delay_ms=100,
                      sampling_rate_hz=60,
                      intention_alpha=0.5,
                      smoothing_factor=0.3,
                      snap_enabled=False):
    """
    Adjusts cursor positions towards the (look-ahead) target position to estimate intent.
    Assumes Y columns: [CursorX, CursorY, TargetX, TargetY, Radius, ...]
    Returns a modified copy of Y.
    """
    Y_refit      = Y.copy()
    shift_frames = int(latency_ms     / (1000 / sampling_rate_hz))
    delay_frames = int(spawn_delay_ms / (1000 / sampling_rate_hz))

    for tid in np.unique(trial_ids):
        idx                = np.where(trial_ids == tid)[0]
        previous_pos       = None
        frames_since_spawn = 0
        last_target_pos    = np.array([np.nan, np.nan])

        for i in range(len(idx)):
            curr      = idx[i]
            cursor_xy = Y_refit[curr, 0:2]
            target_xy = Y_refit[curr, 2:4]

            # 0. Track target age
            target_alive = not np.any(np.isnan(target_xy))
            if target_alive:
                if np.array_equal(target_xy, last_target_pos):
                    frames_since_spawn = 0
                else:
                    frames_since_spawn += 1
                last_target_pos = target_xy.copy()
            else:
                frames_since_spawn = 0
                last_target_pos    = np.array([np.nan, np.nan])

            # 1. Intention blending
            if target_alive and frames_since_spawn >= delay_frames and (i + 1 < len(idx)):
                next_pt       = idx[i + 1]
                lookahead_idx = idx[min(i + shift_frames, len(idx) - 1)]
                goal_xy       = Y_refit[lookahead_idx, 2:4]
                if not np.any(np.isnan(goal_xy)):
                    v_actual     = Y_refit[next_pt, 0:2] - cursor_xy
                    speed        = np.linalg.norm(v_actual)
                    v_intent     = goal_xy - cursor_xy
                    dist_to_goal = np.linalg.norm(v_intent)
                    if dist_to_goal > 0:
                        ideal_next = cursor_xy + (v_intent / dist_to_goal * speed)
                        Y_refit[next_pt, 0:2] = (
                            (1 - intention_alpha) * Y_refit[next_pt, 0:2]
                            + intention_alpha * ideal_next
                        )

            # 2. Dynamic snapping
            if snap_enabled and target_alive:
                target_r = Y_refit[curr, 4] if not np.isnan(Y_refit[curr, 4]) else distance_threshold
                if np.linalg.norm(Y_refit[curr, 0:2] - target_xy) < target_r:
                    Y_refit[curr, 0:2] = target_xy

            # 3. Smoothing
            if previous_pos is not None:
                Y_refit[curr, 0:2] = (
                    smoothing_factor * Y_refit[curr, 0:2]
                    + (1 - smoothing_factor) * previous_pos
                )
            previous_pos = Y_refit[curr, 0:2].copy()

    return Y_refit


# ============================================================
# DATA LOADING
# ============================================================

def load_refit_data(npy_file, hand, col_idx_df, refit_baseline_trials=True):
    """
    Loads trials 1-15 for one participant.

    Returns
    -------
    X         : (N, F) pelvis-centric body features (same as held_out_test)
    Y_raw     : (N, 2) unmodified cursor position - ground truth
    Y_refit   : (N, 2) ReFIT-adjusted cursor position - training labels
    trial_ids : (N,)   trial index per frame
    """
    raw_data  = np.load(npy_file)
    trial_ids = detect_trials(raw_data[:, 0])

    keep      = np.isin(trial_ids, ALL_TRIALS)
    raw_data  = raw_data[keep]
    trial_ids = trial_ids[keep]

    full_mask, _ = get_column_mask(raw_data, col_idx_df, get_trained_parts(hand))
    X = convert_global_to_pelvis_centric(raw_data[:, full_mask])

    Y_task = raw_data[:, Y_TASK_START:Y_TASK_END].astype(float)
    Y_raw  = Y_task[:, :2].copy()

    if refit_baseline_trials:
        # As in the real experiment: every trial in the buffer is adjusted
        Y_task_refit = apply_refit_logic(X, Y_task, trial_ids, **REFIT_PARAMS)
    else:
        # Alternative: only decoder-trial labels are adjusted
        Y_task_refit = Y_task.copy()
        dec = np.isin(trial_ids, DECODER_TRIALS)
        Y_task_refit[dec] = apply_refit_logic(X[dec], Y_task[dec], trial_ids[dec], **REFIT_PARAMS)

    return X, Y_raw, Y_task_refit[:, :2], trial_ids


# ============================================================
# HELD-OUT CV
# ============================================================

def run_refit_held_out_cv(X, Y_raw, Y_refit, trial_ids, n_held_out=1):
    """
    For each combination of `n_held_out` baseline trials: train on the remaining
    trials 1-15 with ReFIT labels, test on the held-out trials against Y_raw.

    Returns
    -------
    corr_x, corr_y, corr_mean : lists of per-fold correlations
    """
    corr_x, corr_y, corr_mean = [], [], []

    for held_out in combinations(BASELINE_TRIALS, n_held_out):
        train_mask = np.isin(trial_ids, [t for t in ALL_TRIALS if t not in held_out])
        test_mask  = np.isin(trial_ids, list(held_out))

        X_train_norm, X_test_norm, _, _ = preprocess_inputs(
            X[train_mask], X[test_mask], CONFIG["variance_threshold"]
        )

        # Output scaler fitted on the training labels only, applied to the ground truth
        Y_train_norm, _, scaler_y = preprocess_outputs(Y_refit[train_mask], Y_refit[train_mask])

        model  = Ridge(alpha=CONFIG["ridge_alpha"]).fit(X_train_norm, Y_train_norm)
        Y_pred = scaler_y.inverse_transform(model.predict(X_test_norm))
        Y_true = Y_raw[test_mask]

        rx = safe_corr(Y_true[:, 0], Y_pred[:, 0])
        ry = safe_corr(Y_true[:, 1], Y_pred[:, 1])
        corr_x.append(float(rx))
        corr_y.append(float(ry))
        corr_mean.append(float(np.nanmean([rx, ry])))

    return corr_x, corr_y, corr_mean


# ============================================================
# MAIN
# ============================================================

def refit_held_out_decoder_testing(PARTICIPANT_FILES, col_idx_path,
                                   refit_baseline_trials=True, n_held_out=1,
                                   seed=42, verbose=True):
    """
    Runs the ReFIT held-out test for every participant in PARTICIPANT_FILES.

    Returns
    -------
    results_correlation_mean : dict {participant_code: [r per fold]}
    """
    if seed is not None:
        np.random.seed(seed)   # preprocess_inputs draws its noise from the global generator

    col_idx_df = pd.read_csv(col_idx_path)
    results_correlation_mean = {}

    for code, info in PARTICIPANT_FILES.items():
        X, Y_raw, Y_refit, trial_ids = load_refit_data(
            info["npy"], info["hand"], col_idx_df, refit_baseline_trials
        )
        _, _, corr_mean = run_refit_held_out_cv(X, Y_raw, Y_refit, trial_ids, n_held_out)
        results_correlation_mean[code] = corr_mean

    if verbose:
        print_results_dict("results_correlation_mean_reFIT", results_correlation_mean)

    return results_correlation_mean
