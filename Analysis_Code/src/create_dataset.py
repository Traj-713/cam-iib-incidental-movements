"""
Builds the main_dataset from the RAW data folder.
The raw data is turned into a hierarchy of data for each participant. This is ordered as follows:
# =============================================================================
# PARTICIPANT HIERARCHY STRUCTURE
# =============================================================================
# participant_obj (dict)
# ├── participant_id          : str   e.g. "P02" or "P02_2"
# ├── metadata (dict)
# │   ├── base_id             : str   e.g. "P02"
# │   ├── handedness          : str   "R" or "L"
# │   ├── session             : int   1 or 2
# │   ├── suspicious          : bool
# │   └── noisy               : bool
# ├── source_folder           : str
# ├── processed_timestamp     : str (ISO 8601)
# ├── raw_shape               : tuple
# ├── n_trials                : int
# ├── segmentation_ok         : bool
# ├── proportion_decoder_popped        : float
# ├── proportion_decoder_stuck         : float
# ├── proportion_refit_decoder_popped  : float
# ├── proportion_refit_decoder_stuck   : float
# ├── decoder                 : decoder_package (joblib)
# ├── reFit_decoder           : decoder_package (joblib)
# └── trials (list of dicts)
#     └── trial_dict
#         ├── trial_id                : int  (1–16)
#         ├── control_label           : str  ("baseline" | "decoder" | "refit")
#         ├── control_method_value    : int
#         ├── start_idx_global        : int
#         ├── end_idx_global          : int
#         ├── n_samples               : int
#         ├── duration                : float (s)
#         ├── data                    : np.ndarray (n_samples x n_cols)
#         ├── expected_n_targets      : int (10)
#         ├── actual_n_targets        : int
#         ├── segmentation_ok         : bool
#         ├── n_targets_popped        : int
#         ├── n_targets_stuck         : int
#         └── targets (list of dicts)
#             └── target_dict
#                 ├── target_id           : int  (1-indexed within trial)
#                 ├── target_pos          : [float, float]  (x, y pixels)
#                 ├── start_idx_trial     : int
#                 ├── end_idx_trial       : int
#                 ├── start_idx_global    : int
#                 ├── end_idx_global      : int
#                 ├── n_samples           : int
#                 ├── duration            : float (s)
#                 ├── data                : np.ndarray (n_samples x n_cols)
#                 ├── distance_trace (dict)
#                 │   ├── t_rel           : np.ndarray (s, relative to target onset)
#                 │   └── distance        : np.ndarray (px, cursor-to-target Euclidean)
#                 ├── flags (dict)
#                 │   ├── segmentation_ok : bool
#                 │   ├── stuck           : bool
#                 │   ├── success         : None
#                 │   └── popped          : bool
#                 ├── metrics (dict)
#                 │   ├── max_time_alive  : float (s, duration target was alive)
#                 │   ├── mean_distance   : float (px)
#                 │   ├── final_distance  : float (px)
#                 │   ├── time_to_target  : float (s)   — NaN if never acquired
#                 │   ├── approach_speed  : float (px/s) — NaN if never acquired
#                 │   ├── path_efficiency : float [0,1]  — NaN if never acquired
#                 │   ├── steady_state_error : float (px)
#                 │   ├── accumulated_error : float (px)
#                 │   ├── starting_error : float (px)
#                 │   ├── dial_in_time    : float (s)   — NaN if never acquired
#                 │   ├── time_in_target  : float [0,1]
#                 └── └── overshoot       : float (px)  — NaN if never acquired
#
# Trial IDs by group:
#     baseline : {1, 2, 3, 4, 5, 7, 9, 11, 13, 15}  (1–5 are pre-decoder)
#     decoder  : {6, 8, 10, 12, 14}
#     refit    : {16}
# =============================================================================

Expected raw folder name format:
    P02_l1s_20260227-174859
    ^    ^   ^
    |    |   timestamp (ignored)
    |    flags: handedness (r/l), session (1/2), suspicious (s), noisy (n)
    participant base ID

Dependencies (no local imports):
    numpy, joblib, scikit-learn
"""

import sys
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Tuple

# =============================================================================
# CONFIG
# =============================================================================
# RAW_DIR     = Path("data/MainData_RAW")
MASTER_FILE = Path("data/main_dataset.joblib")
# =============================================================================

# Column indices
IDX_TIMESTAMP      = 0
IDX_CB_X           = 134
IDX_CB_Y           = 135
IDX_CB_X_RAW       = 136
IDX_CB_Y_RAW       = 137              
IDX_TARG_X         = 138
IDX_TARG_Y         = 139
IDX_TIME_TO_POP    = 142
IDX_TRIAL          = 143
IDX_CONTROL_METHOD = 144
TARGET_RADIUS      = 60

# Trial groups
BASELINE_TRIALS          = {1, 2, 3, 4, 5, 7, 9, 11, 13, 15}
DECODER_TRIALS           = {6, 8, 10, 12, 14}
REFIT_TRIALS             = {16}

EXPECTED_N_TRIALS            = 16
EXPECTED_N_TARGETS_PER_TRIAL = 10

CENTRE = [960, 560]
RADIUS = 550


# =============================================================================
# Participant ID parsing
# =============================================================================

def parse_participant_flags(folder_name: str) -> Dict[str, Any]:
    tokens = folder_name.split("_")
    if len(tokens) < 2:
        raise ValueError(f"Folder '{folder_name}' does not match '<ID>_<flags>_<timestamp>'.")

    base_id = tokens[0]
    flags   = tokens[1].lower()

    if "r" in flags:
        handedness = "R"
    elif "l" in flags:
        handedness = "L"
    else:
        raise ValueError(f"No handedness flag in '{flags}' from '{folder_name}'.")

    if "2" in flags:
        session = 2
    elif "1" in flags:
        session = 1
    else:
        raise ValueError(f"No session flag in '{flags}' from '{folder_name}'.")

    suspicious   = "s" in flags
    noisy        = "n" in flags
    hierarchy_id = base_id if session == 1 else f"{base_id}_2"

    return {
        "base_id":      base_id,
        "hierarchy_id": hierarchy_id,
        "handedness":   handedness,
        "session":      session,
        "suspicious":   suspicious,
        "noisy":        noisy,
    }


def control_label_from_trial_id(trial_id: int) -> str:
    if trial_id in BASELINE_TRIALS: return "baseline"
    if trial_id in DECODER_TRIALS:  return "decoder"
    if trial_id in REFIT_TRIALS:    return "refit"
    return "unknown"


# =============================================================================
# Distance trace
# =============================================================================

def compute_target_distance_trace(target_data: np.ndarray) -> Dict[str, np.ndarray]:
    if len(target_data) == 0:
        return {"t_rel": np.array([]), "distance": np.array([])}
    distance = np.sqrt(
        (target_data[:, IDX_CB_X] - target_data[:, IDX_TARG_X]) ** 2
      + (target_data[:, IDX_CB_Y] - target_data[:, IDX_TARG_Y]) ** 2
    )
    t = target_data[:, IDX_TIMESTAMP]
    return {"t_rel": t - t[0], "distance": distance}


# =============================================================================
# Target metrics
# =============================================================================

def compute_target_metrics(
    target_data: np.ndarray,
    distance_trace: Dict[str, np.ndarray],
    stuck: bool,
    target_radius: float = TARGET_RADIUS,
    stable_hold_duration: float = 0.3,
    steady_state_window: float = 2.0,
    pad_to: int = 600,
) -> Dict[str, float]:
    nan_result = {k: np.nan for k in [
        "time_to_target", "approach_speed", "path_efficiency",
        "steady_state_error", "accumulated_error", "starting_error",
        "dial_in_time", "time_in_target", "overshoot",
    ]}
    print("THIS IS NEW")
    t_rel    = distance_trace["t_rel"]
    distance = distance_trace["distance"]

    if len(distance) == 0:
        return nan_result

    # LOCF pad to pad_to samples
    if len(distance) < pad_to:
        pad_length  = pad_to - len(distance)
        dt          = np.mean(np.diff(t_rel)) if len(t_rel) > 1 else 1 / 120
        dist_padded = np.concatenate([distance, np.full(pad_length, distance[-1])])
        t_padded    = np.concatenate([t_rel, t_rel[-1] + dt * np.arange(1, pad_length + 1)])
    else:
        dist_padded = distance[:pad_to]
        t_padded    = t_rel[:pad_to]

    window_mask        = t_padded >= (t_padded[-1] - steady_state_window)
    steady_state_error = float(np.mean(dist_padded[window_mask])) if np.any(window_mask) else np.nan
    excess             = np.maximum(dist_padded - target_radius, 0.0)
    dur                = t_padded[-1] - t_padded[0]
    accumulated_error  = float(np.trapezoid(excess, t_padded) / dur) if dur > 0 else np.nan
    starting_error     = float(dist_padded[0])

    if stuck:
        return {**nan_result, "accumulated_error": accumulated_error}

    inside   = distance < target_radius
    acquired = bool(np.any(inside))

    if not acquired:
        return {**nan_result,
                "steady_state_error": steady_state_error,
                "accumulated_error":  accumulated_error,
                "starting_error":     starting_error}

    first_entry_idx = int(np.argmax(inside))
    time_to_target  = float(t_rel[first_entry_idx])

    if first_entry_idx >= 2 and (t_rel[first_entry_idx] - t_rel[0]) > 0:
        slope, _       = np.polyfit(t_rel[:first_entry_idx + 1],
                                    distance[:first_entry_idx + 1], 1)
        approach_speed = float(-slope)
    else:
        approach_speed = np.nan

    path_length = float(np.sum(np.sqrt(
        np.diff(target_data[:, IDX_CB_X]) ** 2
      + np.diff(target_data[:, IDX_CB_Y]) ** 2
    )))
    path_efficiency = float(min(float(distance[0]) / path_length, 1.0)) if path_length > 0 else np.nan

    stable_entry_time = np.nan
    in_seg, seg_start_idx = False, None
    for i, is_in in enumerate(inside):
        if is_in and not in_seg:
            seg_start_idx, in_seg = i, True
        elif not is_in and in_seg:
            if t_rel[i - 1] - t_rel[seg_start_idx] >= stable_hold_duration:
                stable_entry_time = float(t_rel[seg_start_idx])
                break
            in_seg = False
    if in_seg and np.isnan(stable_entry_time):
        if t_rel[-1] - t_rel[seg_start_idx] >= stable_hold_duration:
            stable_entry_time = float(t_rel[seg_start_idx])
    dial_in_time = stable_entry_time - time_to_target if not np.isnan(stable_entry_time) else np.nan

    return {
        "time_to_target":     time_to_target,
        "approach_speed":     approach_speed,
        "path_efficiency":    path_efficiency,
        "steady_state_error": steady_state_error,
        "accumulated_error":  accumulated_error,
        "starting_error":     starting_error,
        "dial_in_time":       dial_in_time,
        "time_in_target":     float(np.mean(inside)),
        "overshoot":          max(0.0, float(np.max(distance[first_entry_idx:])) - target_radius),
    }


# =============================================================================
# Trial segmentation
# =============================================================================

def find_contiguous_true_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    segments, in_seg, start = [], False, None
    for i, val in enumerate(mask):
        if val and not in_seg:
            start, in_seg = i, True
        elif not val and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(mask)))
    return segments


def split_trial_into_targets(trial_data: np.ndarray, trial_start_global: int) -> List[Dict[str, Any]]:
    if len(trial_data) == 0:
        return []

    valid_mask = ~(np.isnan(trial_data[:, IDX_TARG_X]) | np.isnan(trial_data[:, IDX_TARG_Y]))
    targets    = []

    for target_id, (s, e) in enumerate(find_contiguous_true_segments(valid_mask), start=1):
        td         = trial_data[s:e]
        # cursor_xy  = td[:, [IDX_CB_X, IDX_CB_Y]]
        cursor_xy_RAW  = td[:, [IDX_CB_X_RAW, IDX_CB_Y_RAW]]
        cursor_dist_from_centre_RAW = np.linalg.norm(CENTRE - cursor_xy_RAW, axis=1)
        stuck = bool(np.mean(np.mean(cursor_dist_from_centre_RAW) >= RADIUS))
        # stuck      = bool(np.mean(np.linalg.norm(np.array(CENTRE) - cursor_xy, axis=1) >= RADIUS))
        timestamps = td[:, IDX_TIMESTAMP]
        time_alive = td[:, IDX_TIME_TO_POP]
        dist_trace = compute_target_distance_trace(td)
        metrics    = compute_target_metrics(td, dist_trace, stuck=stuck)

        targets.append({
            "target_id":        target_id,
            "target_pos":       [float(td[0, IDX_TARG_X]), float(td[0, IDX_TARG_Y])],
            "start_idx_trial":  int(s),
            "end_idx_trial":    int(e - 1),
            "start_idx_global": int(trial_start_global + s),
            "end_idx_global":   int(trial_start_global + e - 1),
            "n_samples":        int(len(td)),
            "duration":         float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0,
            "data":             td,
            "distance_trace":   dist_trace,
            "flags": {
                "segmentation_ok": True,
                "stuck":           stuck,
                "success":         None,
                "popped":          not bool(np.any(time_alive >= 5.0)),
            },
            "metrics": {
                "max_time_alive": float(np.nanmax(time_alive)) if len(time_alive) > 0 else np.nan,
                "mean_distance":  float(np.mean(dist_trace["distance"])) if len(dist_trace["distance"]) > 0 else np.nan,
                "final_distance": float(dist_trace["distance"][-1]) if len(dist_trace["distance"]) > 0 else np.nan,
                **metrics,
            },
        })

    return targets


# =============================================================================
# Hierarchy builder
# =============================================================================

def build_hierarchical_participant(raw_folder: str) -> Dict[str, Any]:
    raw_folder  = Path(raw_folder)
    decoder_pkg = joblib.load(raw_folder / "Decoder"       / "decoder_package.pkl")
    refit_pkg   = joblib.load(raw_folder / "Decoder_reFit" / "decoder_package.pkl")
    data        = np.load(raw_folder / "participant_data.npy")

    if data.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {data.shape}")

    metadata       = parse_participant_flags(raw_folder.name)
    participant_id = metadata["hierarchy_id"]

    raw_trial_vals    = data[:, IDX_TRIAL]
    finite_trial_vals = raw_trial_vals[np.isfinite(raw_trial_vals)]
    if len(finite_trial_vals) == 0:
        raise ValueError("No finite trial IDs found.")

    trial_ids = sorted(np.unique(finite_trial_vals[finite_trial_vals >= 0].astype(int)).tolist())
    trials    = []

    for trial_id in trial_ids:
        trial_mask   = raw_trial_vals == trial_id
        trial_data   = data[trial_mask]
        if len(trial_data) == 0:
            continue

        timestamps       = trial_data[:, IDX_TIMESTAMP]
        global_indices   = np.where(trial_mask)[0]
        start_idx_global = int(global_indices[0])
        finite_control   = trial_data[:, IDX_CONTROL_METHOD]
        finite_control   = finite_control[np.isfinite(finite_control)]

        targets = split_trial_into_targets(trial_data, start_idx_global)

        trials.append({
            "trial_id":             int(trial_id),
            "control_label":        control_label_from_trial_id(int(trial_id)),
            "control_method_value": int(np.round(np.median(finite_control))) if len(finite_control) > 0 else None,
            "start_idx_global":     start_idx_global,
            "end_idx_global":       int(global_indices[-1]),
            "n_samples":            int(len(trial_data)),
            "duration":             float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0,
            "data":                 trial_data,
            "expected_n_targets":   EXPECTED_N_TARGETS_PER_TRIAL,
            "actual_n_targets":     len(targets),
            "segmentation_ok":      len(targets) == EXPECTED_N_TARGETS_PER_TRIAL,
            "targets":              targets,
            "n_targets_popped":     sum(t["flags"]["popped"] for t in targets),
            "n_targets_stuck":      sum(t["flags"]["stuck"]  for t in targets),
        })

    return {
        "participant_id":    participant_id,
        "metadata": {
            "base_id":    metadata["base_id"],
            "handedness": metadata["handedness"],
            "session":    metadata["session"],
            "suspicious": metadata["suspicious"],
            "noisy":      metadata["noisy"],
        },
        "source_folder":       str(raw_folder),
        "processed_timestamp": datetime.now().isoformat(timespec="seconds"),
        "raw_shape":           tuple(data.shape),
        "n_trials":            len(trials),
        "segmentation_ok":     len(trials) == EXPECTED_N_TRIALS,
        "trials":              trials,
        "proportion_decoder_popped":
            sum(t["n_targets_popped"] for t in trials if t["control_label"] == "decoder") / 50,
        "proportion_decoder_stuck":
            sum(t["n_targets_stuck"]  for t in trials if t["control_label"] == "decoder") / 50,
        "proportion_refit_decoder_popped":
            sum(t["n_targets_popped"] for t in trials if t["control_label"] == "refit") / 10,
        "proportion_refit_decoder_stuck":
            sum(t["n_targets_stuck"]  for t in trials if t["control_label"] == "refit") / 10,
        "decoder":       decoder_pkg,
        "reFit_decoder": refit_pkg,
    }


# =============================================================================
# Summary
# =============================================================================

def print_summary(master: dict) -> None:
    print("=" * 60)
    print(f"Master hierarchy - {len(master)} participants")
    print("=" * 60)
    for pid, obj in sorted(master.items()):
        m = obj["metadata"]
        print(f"  {pid:8s}  hand={m['handedness']}  session={m['session']}  "
              f"suspicious={str(m['suspicious']):5s}  noisy={str(m['noisy']):5s}  "
              f"trials={obj['n_trials']}")
    print("=" * 60)


# =============================================================================
# Entry point
# =============================================================================



def dataset_creator(RAW_DIR):

    print(f"Raw data  : {RAW_DIR}")
    print(f"Master    : {MASTER_FILE}\n")

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DIR}")

    master, n_ok, n_fail = {}, 0, 0

    for folder in sorted(RAW_DIR.iterdir()):
        if not folder.is_dir():
            continue
        name   = folder.name
        tokens = name.split("_")

        if "FAILED" in name:
            print(f"  SKIP (FAILED): {name}")
            continue
        if not (tokens[0].startswith("P") and tokens[0][1:].isdigit()):
            print(f"  SKIP (unrecognised format): {name}")
            continue

        # print(f"Processing: {name}")
        try:
            obj = build_hierarchical_participant(str(folder))
            master[obj["participant_id"]] = obj
            # print(f"  OK -> {obj['participant_id']}")
            n_ok += 1
        except Exception as exc:
            print(f"  ERROR: {exc}")
            n_fail += 1

    print(f"\n{n_ok} participants built, {n_fail} failed.\n")

    MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(master, MASTER_FILE)
    print(f"\nSaved -> {MASTER_FILE}\n")



# if __name__ == "__main__":
#     dataset_creator()