import os
import numpy as np
from datetime import datetime, timezone
from typing import List, Sequence, Optional, Dict, Any, Tuple

# change these accordingly
file_path = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData"
# file_name = "local_test"

# ---------- Your lists ----------
rigidBodyParts = ['Pelvis', 'Ab', 'Chest', 'Neck', 'Head', 'LShoulder', 'LUArm',
                  'LFArm', 'LHand', 'LThumb1', 'LThumb2', 'LThumb3', 'LIndex1', 'LIndex2',
                  'LIndex3', 'LMiddle1', 'LMiddle2', 'LMiddle3', 'LRing1', 'LRing2', 'LRing3',
                  'LPinky1', 'LPinky2', 'LPinky3', 'RShoulder', 'RUArm', 'RFArm', 'RHand', 'RThumb1',
                  'RThumb2', 'RThumb3', 'RIndex1', 'RIndex2', 'RIndex3', 'RMiddle1', 'RMiddle2', 'RMiddle3',
                  'RRing1', 'RRing2', 'RRing3', 'RPinky1', 'RPinky2', 'RPinky3',
                  'LThigh', 'LShin', 'LFoot', 'LToe', 'RThigh', 'RShin', 'RFoot', 'RToe']

bodyParts = ['Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
             'LShoulder', 'LUArm', 'LFArm', 'LHand',
             'RShoulder', 'RUArm', 'RFArm', 'RHand',
             'LThigh', 'LShin', 'LFoot',
             'RThigh', 'RShin', 'RFoot']

# ---------- Unique path maker for .npy ----------
def make_unique_npy_path(base_dir: str, base_name: str = "session") -> str:
    os.makedirs(base_dir, exist_ok=True)
    base = os.path.join(base_dir, f"{base_name}.npy")
    if not os.path.exists(base):
        return base
    i = 1
    while True:
        cand = os.path.join(base_dir, f"{base_name}{i}.npy")
        if not os.path.exists(cand):
            return cand
        i += 1

# ---------- Column helpers ----------
STATE_FIELDS = ["qx","qy","qz","qw","px","py","pz"]

SCREEN_NAME = "Screen"
SCREEN_FIELDS = ["qx","qy","qz","qw", "px","py","pz"]

def build_keep_indices(rigid_names: List[str], keep_names: List[str]) -> List[int]:
    name_to_idx = {n: i for i, n in enumerate(rigid_names)}
    return [name_to_idx[n] for n in keep_names]

def flatten_task_data(taskData) -> List[float]:
    flat = []
    for item in taskData:
        if isinstance(item, (list, tuple, np.ndarray)):
            for v in item:
                flat.append(float(v))
        else:
            flat.append(float(item))
    return flat

# ---------- Logger state (dict) ----------
def init_buffer(
    rigid_names: List[str],
    keep_names: List[str],
    tz: timezone = timezone.utc,
    include_screen: bool = True,
    sample_taskData: Optional[Sequence[Any]] = None
) -> Dict[str, Any]:

    buf: Dict[str, Any] = {}
    buf["rigid_names"] = rigid_names
    buf["keep_names"] = keep_names
    buf["keep_indices"] = build_keep_indices(rigid_names, keep_names)
    buf["tz"] = tz
    buf["include_screen"] = include_screen
    buf["_rows"] = []

    # --- NEW: Generate Mask ---
    # We assume 7 variables per rigid body (Pos x,y,z + Quat x,y,z,w)
    vars_per_body = 7
    total_input_size = len(rigid_names) * vars_per_body
    
    # Create a boolean mask of the full input size
    mask = np.zeros(total_input_size, dtype=bool)
    
    # Create a set for O(1) lookups
    keep_set = set(keep_names)
    
    for i, name in enumerate(rigid_names):
        if name in keep_set:
            start = i * vars_per_body
            end = start + vars_per_body
            mask[start:end] = True
            
    buf["mask"] = mask
    # --------------------------

    # compute task length from an example
    if sample_taskData is None:
        buf["task_len"] = 0
    else:
        buf["task_len"] = len(flatten_task_data(sample_taskData))

    motiv_cols = len(keep_names) * 7
    task_cols = buf["task_len"]
    screen_cols = 7 if include_screen else 0

    # ORDER: timestamp + skeleton + task + screen
    buf["n_cols"] = 1 + motiv_cols + task_cols + screen_cols

    return buf

# ---------- Core logging ----------
def log_frame(
    buf: Dict[str, Any],
    skeletonData: Optional[Sequence[Sequence[float]]],
    taskData: Sequence[Any],
    screenData: Optional[Sequence[float]] = None,
    timestamp: Optional[datetime] = None
) -> None:

    if timestamp is None:
        timestamp = datetime.now(buf["tz"])
    ts = float(timestamp.timestamp())

    # flatten task data
    task_vals = flatten_task_data(taskData)
    if len(task_vals) != buf["task_len"]:
        raise ValueError(
            f"Task data length {len(task_vals)} does not match initial length {buf['task_len']}. "
            "Initialise buffer with a sample_taskData if task format is changing."
        )

    # skeleton
    if skeletonData is None:
        motiv_vals = [np.nan] * (len(buf["keep_names"]) * 7)
    else:
        motiv_vals = []
        for idx in buf["keep_indices"]:
            s = skeletonData[idx]
            motiv_vals.extend([float(s[0]), float(s[1]), float(s[2]), float(s[3]),
                               float(s[4]), float(s[5]), float(s[6])])

    # screen
    screen_vals: List[float] = []
    if buf["include_screen"]:
        if screenData is None:
            screen_vals = [np.nan] * 7
        else:
            qx,qy,qz,qw,px,py,pz = [float(v) for v in screenData]
            screen_vals = [qx,qy,qz,qw,px,py,pz]

    # build row with ORDER: timestamp, skeleton, task, screen
    row = np.empty(buf["n_cols"], dtype=np.float64)
    offset = 0

    # timestamp
    row[offset] = ts
    offset += 1

    # skeleton
    m = len(motiv_vals)
    row[offset:offset+m] = motiv_vals
    offset += m

    # task
    if buf["task_len"] > 0:
        row[offset:offset+buf["task_len"]] = task_vals
        offset += buf["task_len"]

    # screen last
    if buf["include_screen"]:
        row[offset:offset+7] = screen_vals
        offset += 7

    buf["_rows"].append(row)

def as_array(buf: Dict[str, Any]) -> np.ndarray:
    if not buf["_rows"]:
        return np.empty((0, buf["n_cols"]), dtype=np.float64)
    return np.vstack(buf["_rows"])

def get_datetime():
    now = datetime.now(timezone.utc)
    date_int = int(now.strftime("%Y%m%d"))
    time_int = int(now.strftime("%H%M%S"))
    return date_int, time_int

def save_npy(buf: Dict[str, Any], save_folder) -> str:
    out_dir = file_path/save_folder
    out_path = make_unique_npy_path(out_dir, base_name="participant_data")
    arr = as_array(buf)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, arr)
    return out_path

def reset_buffer(buf: Dict[str, Any],) -> None:
    buf["_rows"].clear()
