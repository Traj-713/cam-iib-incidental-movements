import os
import numpy as np
import pandas as pd

from sklearn.utils import shuffle
from sklearn.linear_model import Ridge
from sklearn.metrics import explained_variance_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import VarianceThreshold


# ============================================================
# CONFIG
# ============================================================

VAR_THRESH = True
WINDOWING = False

CONFIG = {
    "variance_threshold": 1e-5,
    "ridge_alpha": 10.0,
    "screen_width": 1920,
    "screen_height": 1080,
}

# Y indices
Y_START_COL = 134
Y_END_COL = 136

# Body-part groups
BASE_BODY_PARTS = [
    "Pelvis",
    "Ab", "Chest", "Neck", "Head",
    "LShoulder", "LUArm", "LFArm", "LHand",
    "RShoulder", "RUArm", "RFArm", "RHand",
]

LEFT_ARM_PARTS = ["LShoulder", "LUArm", "LFArm", "LHand"]
RIGHT_ARM_PARTS = ["RShoulder", "RUArm", "RFArm", "RHand"]


# ============================================================
# PARTICIPANT FILES
# ============================================================
import re

# MAIN_DATA_ROOT = "/Users/Alex/Desktop/IIB_Project/my_code_2/MainData"

def build_participant_files(
    root,
    exclude_noisy=True,
    exclude_followup=False,
    exclude_suspicious=False,
):
    """
    Scans `root` for folders matching P##_<hand><session><flags>_<timestamp>.
    Returns a dict keyed by participant code (e.g. "P01" or "P01_2"):
        {
            "P01": {
                "npy":     "<path>/participant_data.npy",
                "decoder": "<path>/Decoder/decoder_package.pkl",
                "hand":    "r",
            },
            ...
        }
    """
    pattern = re.compile(r'^(P\d+)_([rl])(\d+)([ns]*)_\d{8}-\d{6}$', re.IGNORECASE)

    result = {}
    for folder in sorted(os.listdir(root)):
        m = pattern.match(folder)
        if not m:
            continue

        pid, hand, session, flags = m.group(1), m.group(2), m.group(3), m.group(4).lower()

        if exclude_noisy     and 'n' in flags: continue
        if exclude_suspicious and 's' in flags: continue
        if exclude_followup  and session != '1': continue

        code = pid if session == '1' else f"{pid}_{session}"

        folder_path = os.path.join(root, folder)
        npy_path     = os.path.join(folder_path, "participant_data.npy")
        decoder_path = os.path.join(folder_path, "Decoder", "decoder_package.pkl")

        result[code] = {
            "npy":     npy_path,
            "decoder": decoder_path,
            "hand":    hand.lower(),
        }

    return result





# ============================================================
# MATH HELPERS
# ============================================================

def quat_inv(q):
    qi = q.copy()
    qi[..., :3] *= -1.0
    return qi


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return np.stack([x, y, z, w], axis=-1)


def quat_to_rotmat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.empty(q.shape[:-1] + (3, 3))

    R[..., 0, 0] = 1 - 2 * (yy + zz)
    R[..., 0, 1] = 2 * (xy - wz)
    R[..., 0, 2] = 2 * (xz + wy)

    R[..., 1, 0] = 2 * (xy + wz)
    R[..., 1, 1] = 1 - 2 * (xx + zz)
    R[..., 1, 2] = 2 * (yz - wx)

    R[..., 2, 0] = 2 * (xz - wy)
    R[..., 2, 1] = 2 * (yz + wx)
    R[..., 2, 2] = 1 - 2 * (xx + yy)

    return R


def average_quaternions_and_positions(data):
    data_in = np.atleast_2d(data)
    n_frames, n_cols = data_in.shape
    n_segments = n_cols // 7

    data_reshaped = data_in.reshape(n_frames, n_segments, 7).copy()
    quats = data_reshaped[..., :4]
    pos = data_reshaped[..., 4:]

    if n_frames > 1:
        q_ref = quats[0:1, :, :]
        dots = np.sum(quats * q_ref, axis=-1)
        signs = np.sign(dots)
        signs[signs == 0] = 1
        quats_aligned = quats * signs[..., np.newaxis]
    else:
        quats_aligned = quats

    q_avg = np.mean(quats_aligned, axis=0)
    norm = np.linalg.norm(q_avg, axis=-1, keepdims=True)
    q_avg = q_avg / np.where(norm == 0, 1, norm)

    p_avg = np.mean(pos, axis=0)
    return np.concatenate([q_avg, p_avg], axis=-1).flatten()


def remove_bias(data, bias):
    input_is_1d = (data.ndim == 1)
    data_in = np.atleast_2d(data)

    n_frames, n_cols = data_in.shape
    n_segments = n_cols // 7

    data_reshaped = data_in.reshape(n_frames, n_segments, 7)
    bias_reshaped = bias.reshape(1, n_segments, 7)

    result = np.zeros_like(data_reshaped)

    result[..., 4:] = data_reshaped[..., 4:] - bias_reshaped[..., 4:]

    q_data = data_reshaped[..., :4]
    q_bias = bias_reshaped[..., :4]
    q_bias_inv = quat_inv(q_bias)
    result[..., :4] = quat_mul(q_bias_inv, q_data)

    output = result.reshape(n_frames, n_cols)
    return output.flatten() if input_is_1d else output


# ============================================================
# DATASET PROCESSING
# ============================================================

def get_trained_parts(hand):
    trained_parts = BASE_BODY_PARTS.copy()
    if hand == "r":
        trained_parts = [p for p in trained_parts if p not in RIGHT_ARM_PARTS]
    elif hand == "l":
        trained_parts = [p for p in trained_parts if p not in LEFT_ARM_PARTS]
    else:
        raise ValueError(f"Unknown hand: {hand!r}")
    return trained_parts


def get_column_mask(data, col_idx_df, trained_parts):
    num_cols = data.shape[1]
    mask = np.zeros(num_cols, dtype=bool)

    for _, row in col_idx_df.iterrows():
        name = row["column_name"]
        idx = row["index"]

        if idx >= num_cols:
            continue

        is_body = any(name.startswith(bp + ":") for bp in trained_parts)
        if is_body:
            mask[idx] = True

    return mask, mask[1:134]


def detect_trials(time_data, gap_thresh=0.5):
    trial_ids = np.zeros(len(time_data), dtype=int)
    trial = 1
    trial_ids[0] = trial

    for i in range(1, len(time_data)):
        dt = time_data[i] - time_data[i - 1]
        if dt < 0 or dt > gap_thresh:
            trial += 1
        trial_ids[i] = trial

    return trial_ids


def convert_global_to_pelvis_centric(X):
    n_frames, n_cols = X.shape
    assert n_cols % 7 == 0, "Each segment must have 7 columns."
    n_segments = n_cols // 7

    pelvis_q = X[:, 0:4]
    pelvis_p = X[:, 4:7]

    norm = np.linalg.norm(pelvis_q, axis=1, keepdims=True)
    pelvis_q = pelvis_q / np.where(norm == 0, 1, norm)
    pelvis_q_inv = quat_inv(pelvis_q)
    R_pelvis = quat_to_rotmat(pelvis_q)

    X_new = np.zeros_like(X)

    for s in range(n_segments):
        q = X[:, 7 * s : 7 * s + 4]
        p = X[:, 7 * s + 4 : 7 * s + 7]

        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(nq == 0, 1, nq)

        p_rel = p - pelvis_p
        p_body = np.einsum("nij,nj->ni", R_pelvis.transpose(0, 2, 1), p_rel)
        q_body = quat_mul(pelvis_q_inv, q)

        X_new[:, 7 * s : 7 * s + 4] = q_body
        X_new[:, 7 * s + 4 : 7 * s + 7] = p_body

    return X_new

def split_data_explicit(X, Y, trial_ids, train_indices, test_indices, val_indices=None, seed=42):
    X_with_trial = np.column_stack((trial_ids, X))

    train_mask = np.isin(trial_ids, train_indices)
    test_mask = np.isin(trial_ids, test_indices)

    if val_indices is not None:
        val_mask = np.isin(trial_ids, val_indices)
        X_val, Y_val = X_with_trial[val_mask], Y[val_mask]
    else:
        X_val, Y_val = np.array([]), np.array([])

    X_train, Y_train = shuffle(X_with_trial[train_mask], Y[train_mask], random_state=seed)
    X_test, Y_test = X_with_trial[test_mask], Y[test_mask]

    return X_train, X_val, X_test, Y_train, Y_val, Y_test


def process_dataset_for_participant(participant_code, npy_file, hand, col_idx_path):
    col_idx_df = pd.read_csv(col_idx_path)
    raw_data = np.load(npy_file)

    time_data = raw_data[:, 0]
    Y = raw_data[:, Y_START_COL:Y_END_COL]

    trial_ids = detect_trials(time_data)
    trained_parts = get_trained_parts(hand)

    full_mask, feature_mask = get_column_mask(raw_data, col_idx_df, trained_parts)

    X = raw_data[:, full_mask]
    X = convert_global_to_pelvis_centric(X)

    train_trials = [1, 2, 3, 4, 5] 
    test_trials = [1, 2, 3, 4, 5] 

    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_data_explicit(
        X,
        Y,
        trial_ids,
        train_indices=train_trials,
        test_indices=test_trials,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_val": X_val,
        "Y_train": Y_train,
        "Y_test": Y_test,
        "Y_val": Y_val,
    }


# ============================================================
# MODEL / METRICS
# ============================================================

def preprocess_inputs(X_train, X_test, threshold):
    selector = VarianceThreshold(threshold=threshold)
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test)

    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train_sel)
    X_test_norm = scaler.transform(X_test_sel)

    noise_factor = 0.05
    noise = np.random.normal(0, 1, X_train_norm.shape) * noise_factor
    X_train_norm = X_train_norm + noise

    return X_train_norm, X_test_norm, selector, scaler


def preprocess_inputs_noV(X_train, X_test):
    noise_factor = 5e-5
    noise = np.random.normal(0, 1, X_train.shape) * noise_factor
    X_train_noise = X_train + noise

    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train_noise)
    X_test_norm = scaler.transform(X_test)

    noise_factor = 0.11
    noise = np.random.normal(0, 1, X_train_norm.shape) * noise_factor
    X_train_norm = X_train_norm + noise

    return X_train_norm, X_test_norm, scaler


def preprocess_outputs(Y_train, Y_test):
    scaler = MinMaxScaler(feature_range=(0, 1))
    Y_train_norm = scaler.fit_transform(Y_train)
    Y_test_norm = scaler.transform(Y_test)
    return Y_train_norm, Y_test_norm, scaler


def safe_corr(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan

    return np.corrcoef(y_true, y_pred)[0, 1]


def run_leave_one_trial_out_cv(X_with_trial, Y, variance_threshold, ridge_alpha=10.0, varThresh=True):
    trial_ids = X_with_trial[:, 0].astype(int)
    X_features = X_with_trial[:, 1:]

    unique_trials = np.unique(trial_ids)

    ev_scores = []
    corr_x_scores = []
    corr_y_scores = []
    corr_mean_scores = []

    for held_out_trial in unique_trials:

        train_mask = trial_ids != held_out_trial
        test_mask  = trial_ids == held_out_trial

        X_train_fold, X_test_fold = X_features[train_mask], X_features[test_mask]
        Y_train_fold, Y_test_fold = Y[train_mask],          Y[test_mask]

        if varThresh:
            X_train_norm, X_test_norm, selector, scaler_x = preprocess_inputs(
                X_train_fold, X_test_fold, variance_threshold
            )
        else:
            X_train_norm, X_test_norm, scaler_x = preprocess_inputs_noV(
                X_train_fold, X_test_fold
            )

        Y_train_norm, Y_test_norm, scaler_y = preprocess_outputs(Y_train_fold, Y_test_fold)

        model = Ridge(alpha=ridge_alpha)
        model.fit(X_train_norm, Y_train_norm)

        Y_pred_norm   = model.predict(X_test_norm)
        Y_pred_pixels = scaler_y.inverse_transform(Y_pred_norm)
        Y_test_pixels = scaler_y.inverse_transform(Y_test_norm)

        ev = explained_variance_score(Y_test_pixels, Y_pred_pixels)

        # Compute correlation per axis separately
        rx = safe_corr(Y_test_pixels[:, 0], Y_pred_pixels[:, 0])
        ry = safe_corr(Y_test_pixels[:, 1], Y_pred_pixels[:, 1])
        r_mean = np.nanmean([rx, ry])

        ev_scores.append(float(ev))
        corr_x_scores.append(float(rx))
        corr_y_scores.append(float(ry))
        corr_mean_scores.append(float(r_mean))

    return ev_scores, corr_x_scores, corr_y_scores, corr_mean_scores


# ============================================================
# PRETTY PRINT
# ============================================================

def print_results_dict(dict_name, results_dict):
    print(f"{dict_name} = {{")
    for key, values in results_dict.items():
        values_str = ", ".join(str(v) for v in values)
        print(f'    "{key}": [{values_str}],')
    print("}")


# ============================================================
# MAIN
# ============================================================
def held_out_decoder_testing(PARTICIPANT_FILES, col_idx_path):
    results_explained_variance = {}
    results_correlation_x = {}
    results_correlation_y = {}
    results_correlation_mean = {}

    for participant_code, info in PARTICIPANT_FILES.items():
        # print(f"\nProcessing {participant_code}...")

        data = process_dataset_for_participant(
            participant_code=participant_code,
            npy_file=info["npy"],
            hand=info["hand"],
            col_idx_path=col_idx_path
        )

        ev_scores, corr_x_scores, corr_y_scores, corr_mean_scores = run_leave_one_trial_out_cv(
            X_with_trial=data["X_train"],
            Y=data["Y_train"],
            variance_threshold=CONFIG["variance_threshold"],
            ridge_alpha=CONFIG["ridge_alpha"],
            varThresh=VAR_THRESH,
        )

        results_explained_variance[participant_code] = ev_scores
        results_correlation_x[participant_code] = corr_x_scores
        results_correlation_y[participant_code] = corr_y_scores
        results_correlation_mean[participant_code] = corr_mean_scores

    # print("\n")
    # print_results_dict("results_explained_variance", results_explained_variance)
    # print("\n")
    # print_results_dict("results_correlation_x", results_correlation_x)
    # print("\n")
    # print_results_dict("results_correlation_y", results_correlation_y)
    # print("\n")
    print_results_dict("results_correlation_mean", results_correlation_mean)