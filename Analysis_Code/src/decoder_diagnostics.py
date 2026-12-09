"""
Decoder diagnostics: plot decoder predictions against the ground-truth cursor position.

Uses exactly the same data loading and preprocessing as `held_out_decoder_testing`
(src/held_out_test.py), so the per-trial correlations match `results_correlation_mean`
(up to the random input noise, which is now seeded).

Method (as in held_out_decoder_testing):
  - Data: participant_data.npy, trials split by timestamp gaps (trial IDs start at 1)
  - Inputs: pelvis-centric pose of the pelvis, torso, head and NON-dominant arm
  - Ground truth: displayed cursor position (columns 134-135)
  - Leave-one-trial-out cross-validation over trials 1-5: train on 4, predict the 5th
  - Per fold: VarianceThreshold -> StandardScaler -> Gaussian noise (sigma 0.05, train only)
    -> MinMaxScaler on outputs -> Ridge (alpha 10)
  - Score: Pearson r computed per axis, then averaged
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

from src.held_out_test import (
    CONFIG,
    process_dataset_for_participant,
    preprocess_inputs,
    preprocess_outputs,
    safe_corr,
)


def loto_predictions(npy_file, hand, col_idx_path, seed=42):
    """
    Re-runs the leave-one-trial-out decoder test for one participant and keeps the predictions.

    Returns
    -------
    folds : dict {trial_id: {"Y_true": (n, 2), "Y_pred": (n, 2), "r_x", "r_y", "r_mean"}}
            in trial order. Values are in pixels.
    """
    if seed is not None:
        np.random.seed(seed)   # preprocess_inputs draws its noise from the global generator

    data = process_dataset_for_participant(None, npy_file, hand, col_idx_path)

    # Use the unshuffled test arrays (same trials 1-5) so the plotted traces are in time order
    X_with_trial, Y = data["X_test"], data["Y_test"]
    trial_ids  = X_with_trial[:, 0].astype(int)
    X_features = X_with_trial[:, 1:]

    folds = {}
    for held_out in np.unique(trial_ids):
        train, test = trial_ids != held_out, trial_ids == held_out

        X_train_norm, X_test_norm, _, _ = preprocess_inputs(
            X_features[train], X_features[test], CONFIG["variance_threshold"]
        )
        Y_train_norm, Y_test_norm, scaler_y = preprocess_outputs(Y[train], Y[test])

        model = Ridge(alpha=CONFIG["ridge_alpha"]).fit(X_train_norm, Y_train_norm)
        Y_pred = scaler_y.inverse_transform(model.predict(X_test_norm))
        Y_true = scaler_y.inverse_transform(Y_test_norm)

        r_x = safe_corr(Y_true[:, 0], Y_pred[:, 0])
        r_y = safe_corr(Y_true[:, 1], Y_pred[:, 1])
        folds[int(held_out)] = {
            "Y_true": Y_true, "Y_pred": Y_pred,
            "r_x": r_x, "r_y": r_y, "r_mean": np.nanmean([r_x, r_y]),
        }

    return folds


def plot_loto_fold(participant_code, participant_files, col_idx_path, held_out_trial,
                   seed=42, save_path=None):
    """
    Shows one leave-one-trial-out fold: the decoder is trained on the four other trials
    in 1-5, then used to predict all five, concatenated end to end. The held-out trial is
    shaded. Each trial is labelled with its correlation; the held-out trial's value is the
    test score for this fold, the other four show how well the decoder fits its training data.

    Parameters
    ----------
    participant_code  : e.g. "P02"
    participant_files : output of build_participant_files(RAW_DIR)
    held_out_trial    : trial to leave out (1-5)

    Returns
    -------
    per_trial_r : dict {trial_id: mean of x and y correlation}
    """
    if seed is not None:
        np.random.seed(seed)   # preprocess_inputs draws its noise from the global generator

    info = participant_files[participant_code]
    data = process_dataset_for_participant(None, info["npy"], info["hand"], col_idx_path)

    # Unshuffled arrays (trials 1-5) so the traces are in time order
    X_with_trial, Y = data["X_test"], data["Y_test"]
    trial_ids  = X_with_trial[:, 0].astype(int)
    X_features = X_with_trial[:, 1:]

    if held_out_trial not in trial_ids:
        raise ValueError(f"held_out_trial must be one of {sorted(set(trial_ids))}")

    train = trial_ids != held_out_trial

    # Fit preprocessing and model on the four training trials, then apply to all five
    X_train_norm, X_all_norm, _, _ = preprocess_inputs(
        X_features[train], X_features, CONFIG["variance_threshold"]
    )
    Y_train_norm, Y_all_norm, scaler_y = preprocess_outputs(Y[train], Y)

    model  = Ridge(alpha=CONFIG["ridge_alpha"]).fit(X_train_norm, Y_train_norm)
    Y_pred = scaler_y.inverse_transform(model.predict(X_all_norm))
    Y_true = scaler_y.inverse_transform(Y_all_norm)

    trials = list(np.unique(trial_ids))
    per_trial_r = {
        int(t): np.nanmean([safe_corr(Y_true[trial_ids == t, i], Y_pred[trial_ids == t, i]) for i in (0, 1)])
        for t in trials
    }
    boundaries = np.cumsum([0] + [np.sum(trial_ids == t) for t in trials])
    samples = np.arange(len(Y_true))

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for i, (ax, label) in enumerate(zip(axes, ["x", "y"])):
        ax.plot(samples, Y_true[:, i], color="black", alpha=0.6, label="Ground truth")
        ax.plot(samples, Y_pred[:, i], color="darkorange", linestyle="--", label="Decoder prediction")
        for b in boundaries[1:-1]:
            ax.axvline(b, color="grey", linestyle=":", linewidth=1)
        k = trials.index(held_out_trial)
        ax.axvspan(boundaries[k], boundaries[k + 1], color="grey", alpha=0.15,
                   label="Held-out trial" if i == 0 else None)
        ax.set_ylabel(f"Cursor {label} (px)")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Sample")

    for t, start, end in zip(trials, boundaries[:-1], boundaries[1:]):
        tag = " (held out)" if t == held_out_trial else ""
        axes[0].text((start + end) / 2, 1.02, f"Trial {t}{tag}\nr = {per_trial_r[t]:.2f}",
                     transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=10,
                     fontweight="bold" if t == held_out_trial else "normal")

    fig.suptitle(f"{participant_code} - decoder trained on trials "
                 f"{', '.join(str(t) for t in trials if t != held_out_trial)}", y=1.08)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    return per_trial_r


def plot_loto_trials(participant_code, participant_files, col_idx_path, seed=42, save_path=None):
    """
    Plots the leave-one-trial-out predictions for trials 1-5, concatenated end to end.
    Each trial's prediction comes from a decoder trained on the other four trials.
    Dotted vertical lines mark trial boundaries; each trial is labelled with its mean correlation.

    Parameters
    ----------
    participant_code  : e.g. "P02"
    participant_files : output of build_participant_files(RAW_DIR)

    Returns
    -------
    folds : as returned by loto_predictions
    """
    info  = participant_files[participant_code]
    folds = loto_predictions(info["npy"], info["hand"], col_idx_path, seed=seed)

    Y_true = np.vstack([f["Y_true"] for f in folds.values()])
    Y_pred = np.vstack([f["Y_pred"] for f in folds.values()])
    boundaries = np.cumsum([0] + [len(f["Y_true"]) for f in folds.values()])
    samples = np.arange(len(Y_true))

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for i, (ax, label) in enumerate(zip(axes, ["x", "y"])):
        ax.plot(samples, Y_true[:, i], color="black", alpha=0.6, label="Ground truth")
        ax.plot(samples, Y_pred[:, i], color="darkorange", linestyle="--", label="Decoder prediction")
        for b in boundaries[1:-1]:
            ax.axvline(b, color="grey", linestyle=":", linewidth=1)
        ax.set_ylabel(f"Cursor {label} (px)")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Sample")

    for tid, start, end in zip(folds, boundaries[:-1], boundaries[1:]):
        axes[0].text((start + end) / 2, 1.02, f"Trial {tid}\nr = {folds[tid]['r_mean']:.2f}",
                     transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=10)

    fig.suptitle(participant_code, y=1.08)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    return folds