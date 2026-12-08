"""
Functions to convert numpy files (including screen data) to CSV files for testing purposes
"""

import os
import numpy as np
import csv

# --- your kept parts list ---
bodyParts = ['Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
             'LShoulder', 'LUArm', 'LFArm', 'LHand',
             'RShoulder', 'RUArm', 'RFArm', 'RHand',
             'LThigh', 'LShin', 'LFoot',
             'RThigh', 'RShin', 'RFoot']

# --- fields for skeleton and screen ---
STATE_FIELDS = ["qx", "qy", "qz", "qw", "px", "py", "pz"]     # skeleton
SCREEN_FIELDS = ["qx", "qy", "qz", "qw", "px", "py", "pz"]    # screen 
SCREEN_NAME = "Screen"

# --- task variable names ---
taskData = ["ControlBall_pos", "ControlBall_RAW_pos", "Target_pos", "Target_radius", "Target_speed", "Time_to_Pop", "Trial Number", "Control Method"]


def expand_task_columns(task_list):
    """Expand position-type task variables into x/y columns."""
    task_cols = []
    for name in task_list:
        if name.endswith("_pos"):
            task_cols.append(f"{name}_x")
            task_cols.append(f"{name}_y")
        else:
            task_cols.append(name)
    return task_cols


def column_names(keep_names, include_screen=True):
    """Recreate the correct column order."""
    cols = ["timestamp_s"]

    # Skeleton columns
    for part in keep_names:
        for f in STATE_FIELDS:
            cols.append(f"{part}:{f}")

    # Task columns
    cols.extend(expand_task_columns(taskData))

    # Screen columns
    if include_screen:
        for f in SCREEN_FIELDS:
            cols.append(f"{SCREEN_NAME}:{f}")

    return cols


def npy_to_csv(npy_path: str, include_screen: bool = True) -> str:
    """Convert a .npy file to a CSV and save column index mapping."""
    arr = np.load(npy_path)
    folder, fname = os.path.split(npy_path)
    base, _ = os.path.splitext(fname)

    csv_path = os.path.join(folder, f"{base}_CSV.csv")
    colmap_path = os.path.join(folder, f"{base}_col_name_idx.csv")

    headers = column_names(bodyParts, include_screen=include_screen)

    # --- sanity check ---
    if arr.shape[1] != len(headers):
        raise ValueError(
            f"Column mismatch: array has {arr.shape[1]} columns, expected {len(headers)}.\n"
            f"Expected headers: {headers}"
        )

    # --- write main CSV ---
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(arr)
    print(f"✅ Saved CSV: {csv_path}")

    # # --- write column index → name file ---
    # with open(colmap_path, "w", newline="") as f:
    #     writer = csv.writer(f)
    #     writer.writerow(["index", "column_name"])
    #     for idx, name in enumerate(headers):
    #         writer.writerow([idx, name])
    print(f"📄 Saved column index map: {colmap_path}")




    return csv_path


# --- Example usage ---
if __name__ == "__main__":
    file_name = "Pilot_test_JOSH"
    npy_path = f"/Users/Alex/Desktop/IIB_Project/my_code/experimentData/{file_name}.npy"
    npy_path = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/Pilot_C_20260130-132657/participant_data.npy"
    npy_path = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/testing_only__20260225-161052/participant_data.npy"
    npy_path="/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/AAr_Test_1_20260413-112729/participant_data.npy"
    npy_path='/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData_copy/10TRIALS_WIN_VARTHRESH_20260129-163111/participant_data.npy'
    

    # npy_path = "/Users/Alex/Desktop/IIB_Project/my_code/testData/First_Baselines/reach_baseline.npy"
    npy_to_csv(npy_path, include_screen=True)
