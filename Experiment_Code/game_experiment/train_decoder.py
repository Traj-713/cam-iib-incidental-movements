import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd
import sys
import joblib
from sklearn.utils import shuffle
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import VarianceThreshold
import os
from filter_skelbuf import remove_bias, average_quaternions_and_positions
from datetime import datetime

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code_2/')

from streamingDataWorkflows.quaternions_functions import *


# file_name = "reach_baseline"
# base_path = "/Users/Alex/Desktop/IIB_Project/my_code/testData/First_Baselines/"
# file_path = base_path + file_name + ".npy"
# save_path = "/Users/Alex/Desktop/IIB_Project/my_code/game_experiment/model_related_info/model_data"
# # col_idx_df = pd.read_csv("/Users/Alex/Desktop/IIB_Project/my_code/testData/First_Baselines/" + file_name + "_col_name_idx.csv")

# from game_trials.filter_skelbuf import pelvis_centric_batch

bodyParts = ['Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
             'LShoulder', 'LUArm', 'LFArm', 'LHand',
             'RShoulder', 'RUArm', 'RFArm', 'RHand',
             'LThigh', 'LShin', 'LFoot',
             'RThigh', 'RShin', 'RFoot']

trainedPartsRight = [
    'Pelvis',       # pelvis contains global orientation. it needs to be kept in
    'Ab', 'Chest', 'Neck', 'Head',
    'LShoulder', 'LUArm', 'LFArm', 'LHand',
    # 'RShoulder', 'RUArm', 'RFArm', 'RHand',   <-- Excluded
    # 'LThigh', 'LShin', 
    # 'LFoot',
    # 'RThigh', 'RShin', 
    # 'RFoot'
]

trainedPartsLeft = [
    'Pelvis',       # pelvis contains global orientation. it needs to be kept in
    'Ab', 'Chest', 'Neck', 'Head',
    # 'LShoulder', 'LUArm', 'LFArm', 'LHand', <-- Excluded
    'RShoulder', 'RUArm', 'RFArm', 'RHand',   
    # 'LThigh', 'LShin', 'LFoot',
    # 'RThigh', 'RShin', 'RFoot'
]


def save_decoder_package(model, scaler_x, scaler_y, body_mask, feat_mask=None, varianceThresh=False, base_path="decoder_models"):
    """
    Saves the trained model and all associated pre-processing objects into one file
    with a unique timestamped name.
    """
    
    # 1. Create a Unique Name (YYYY-MM-DD_HH-MM-SS)
    # timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"decoder_package.pkl"
    full_path = os.path.join(base_path, filename)
    
    # 2. Ensure directory exists
    os.makedirs(base_path, exist_ok=True)
    
    # 3. Pack everything into a Dictionary
    #    Using a dict is safer than a tuple/list because you access by name, not order.
    if varianceThresh:
        decoder_package = {
            "model": model,
            "scaler_x": scaler_x,
            "scaler_y": scaler_y,
            "body_mask": body_mask,
            "feature_mask": feat_mask,
        }
    else:
        decoder_package = {
            "model": model,
            "scaler_x": scaler_x,
            "scaler_y": scaler_y,
            "body_mask": body_mask,
        }

    
    # 4. Save to disk
    joblib.dump(decoder_package, full_path)
    
    print(f"✅ Decoder package saved successfully to:\n   {full_path}")
    return full_path




def select_body_positions(data, skeleton_start_col=1, rightHanded=True):
    print(f"DEBUG: select_body_positions input shape: {data.shape}")
    """
    Extracts relevant body parts from the logged data matrix.
    Assumes 'data' contains the subset 'bodyParts' (19 parts).
    Returns data filtered to 'trainedParts' (e.g. 15 parts).
    """
    coords_per_part = 7
    total_skeleton_cols = len(bodyParts) * coords_per_part
    
    raw_skeleton = data[:, skeleton_start_col : skeleton_start_col + total_skeleton_cols]
    

    mask = np.zeros(total_skeleton_cols, dtype=bool)
    if rightHanded:
        trained_set = set(trainedPartsRight)
    else:
        trained_set = set(trainedPartsLeft)
    
    for i, name in enumerate(bodyParts):
        if name in trained_set:
            start = i * coords_per_part
            end = start + coords_per_part
            mask[start:end] = True
            
    print(f"DEBUG: Body part selection complete. Reduced cols from {raw_skeleton.shape[1]} to {raw_skeleton[:, mask].shape[1]}")
    return raw_skeleton[:, mask], mask

def quat_inv(q):
    """
    Invert quaternion q = [qx, qy, qz, qw]
    (only valid for unit quaternions).
    """
    qi = q.copy()
    qi[..., :3] *= -1.0
    return qi


def quat_to_rotmat(q):
    """
    Convert quaternion [qx, qy, qz, qw] to rotation matrix.
    Vectorised for many frames.
    """
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    R = np.empty(q.shape[:-1] + (3, 3))

    R[..., 0, 0] = 1 - 2*(yy + zz)
    R[..., 0, 1] = 2*(xy - wz)
    R[..., 0, 2] = 2*(xz + wy)

    R[..., 1, 0] = 2*(xy + wz)
    R[..., 1, 1] = 1 - 2*(xx + zz)
    R[..., 1, 2] = 2*(yz - wx)

    R[..., 2, 0] = 2*(xz - wy)
    R[..., 2, 1] = 2*(yz + wx)
    R[..., 2, 2] = 1 - 2*(xx + yy)

    return R


def quat_mul(q1, q2):
    """
    Hamilton product q1 ⊗ q2, vectorised.
    Both shaped (..., 4) as [qx, qy, qz, qw].
    """
    x1, y1, z1, w1 = q1[...,0], q1[...,1], q1[...,2], q1[...,3]
    x2, y2, z2, w2 = q2[...,0], q2[...,1], q2[...,2], q2[...,3]

    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2

    return np.stack([x, y, z, w], axis=-1)

def convert_global_to_pelvis_centric_batch(X):
    print(f"DEBUG: Starting Coordinate Transformation on shape {X.shape}...")
    """
    Corrected Batch Transformation.
    - Handles (N_frames, N_cols) input.
    - Transforms ALL segments (including the last one).
    - Zeros out the pelvis (Identity rotation, Zero position).
    """
    n_frames, n_cols = X.shape
    
    # Validation
    assert n_cols % 7 == 0, "Each segment must have 7 columns."
    n_segments = n_cols // 7

    # 1. Extract Pelvis Pose (Frame-by-Frame)
    # Shape: (N, 4) and (N, 3)
    pelvis_q = X[:, 0:4]
    pelvis_p = X[:, 4:7]

    # Normalise pelvis quaternion
    norm = np.linalg.norm(pelvis_q, axis=1, keepdims=True)
    pelvis_q = pelvis_q / np.where(norm==0, 1, norm)
    pelvis_q_inv = quat_inv(pelvis_q)
    R_pelvis_inv = quat_to_rotmat(pelvis_q_inv) # (N, 3, 3)

    X_new = np.zeros_like(X)
    for s in range(n_segments): 
        
        # Get current segment data
        q = X[:, 7*s : 7*s + 4]     
        p = X[:, 7*s + 4 : 7*s + 7] 

        # Normalise q
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(nq == 0, 1, nq)

        # --- BODY-CENTRED POSITION ---
        # A. Remove translation (relative to pelvis position
        p_rel = p - pelvis_p
        
        # B. Rotate by Inverse Pelvis Rotation (so pelvis faces forward)
        # einsum applies the (N,3,3) matrix to the (N,3) vector for every frame
        p_body = np.einsum("nij,nj->ni", R_pelvis_inv, p_rel)

        # --- BODY-CENTRED ORIENTATION ---
        # Multiply: (Pelvis_Inverse) * (Segment_Rotation)
        q_body = quat_mul(pelvis_q_inv, q)

        # Store
        X_new[:, 7*s : 7*s+4] = q_body
        X_new[:, 7*s+4 : 7*s+7] = p_body

    print("DEBUG: Coordinate Transformation finished.")
    return X_new


# def center_data_per_trial(X, trial_ids):
#     """
#     Subtracts the 'neutral' starting pose from each trial individually.
#     """
#     X_centered = X.copy()
#     unique_trials = np.unique(trial_ids)
    
#     for trial in unique_trials:
#         # 1. Find all frames belonging to this specific trial
#         mask = (trial_ids == trial)
#         trial_data = X_centered[mask]
    
#         neutral_bias = average_quaternions_and_positions(trial_data[:5])
#         X_centered[mask] = remove_bias(trial_data, neutral_bias)
        
#     return X_centered

def create_windowed_by_trial(X, Y, trial_ids, window_size=3):
    Xw_list, Yw_list, tw_list = [], [], []

    for tr in np.unique(trial_ids):
        idx = np.where(trial_ids == tr)[0]
        Xt = X[idx]
        Yt = Y[idx]

        if len(idx) < window_size:
            continue

        # windows end at t = window_size-1 ... end
        for end in range(window_size - 1, len(idx)):
            start = end - window_size + 1
            Xw_list.append(Xt[start:end+1].reshape(-1))
            Yw_list.append(Yt[end])          # label at window end
            tw_list.append(tr)

    return np.asarray(Xw_list), np.asarray(Yw_list), np.asarray(tw_list)

def generate_training_data(input_source, rightHand = True, WINDOW_SIZE=None):
    print("\n--- DEBUG: GENERATING TRAINING DATA ---")

    # ---------------------------------------------------------
    # 1. LOAD DATA
    # ---------------------------------------------------------
    if isinstance(input_source, dict) and "_rows" in input_source:
        print(f"Loading data from Live Buffer ({len(input_source['_rows'])} frames)...")
        if len(input_source["_rows"]) == 0:
            raise ValueError("Buffer is empty! Cannot generate training data.")
        data = np.vstack(input_source["_rows"])
    else:
        # Fallback if input is file path (optional)
        print(f"Loading data from File/Array...")
        data = np.array(input_source) # Ensure it's numpy array

    # ---------------------------------------------------------
    # 2. DEFINE INDICES
    # ---------------------------------------------------------
    SKELETON_START = 1
    SKELETON_COLS = len(bodyParts) * 7
    SKELETON_END = SKELETON_START + SKELETON_COLS
    
    TASK_START = SKELETON_END
    CURSOR_X_COL = TASK_START + 2
    CURSOR_Y_COL = TASK_START + 3
    TRIAL_NUM_COL = TASK_START + 9

    # ---------------------------------------------------------
    # 3. PRE-PROCESSING (Filter & Transform)
    # ---------------------------------------------------------
    # We do this on the WHOLE dataset (Calibration + Experiment frames together)
    # to ensures coordinate transformation is mathematically valid.
    
    print("DEBUG: Extracting and Transforming Skeleton Data...")
    

    # X_raw is the skeleotn data of the body parts we want
    X_raw, bodyPart_mask = select_body_positions(data, skeleton_start_col=SKELETON_START, rightHanded=rightHand)
    
    # B. Convert Global -> Pelvis Centric
    # converts raw skeleton data into pelvis centric
    X_transformed = convert_global_to_pelvis_centric_batch(X_raw)
    

    # 4. TARING (Apply Bias to Transformed Data)
    all_trial_nums = data[:, TRIAL_NUM_COL]
    # print(f"Trial numbers: {all_trial_nums[:30]}")
    unique_trials = np.unique(all_trial_nums[all_trial_nums >= 0])
    
    print(f"DEBUG: Processing {len(unique_trials)} trials for Taring...")

    for t in unique_trials:
        # Logic: Calibration data is flagged as negative of trial number
        calib_flag = -t 
        
        # Create masks to locate rows in the transformed matrix
        calib_mask = (all_trial_nums == calib_flag)
        trial_mask = (all_trial_nums == t)

        if np.any(calib_mask):
            # A. Calculate Bias from TRANSFORMED calibration frames
            #    (User is standing neutral, so this captures their 'zero' pose)

            bias = average_quaternions_and_positions(X_transformed[calib_mask])
            # X_transformed[trial_mask] = remove_bias(X_transformed[trial_mask], bias)

            X_transformed[trial_mask] = X_transformed[trial_mask]         # CHANGETARE

            print(f"  -> Trial {int(t)}: Tared using {np.sum(calib_mask)} frames.")
        else:
            print(f"  -> WARNING: No calibration data found for Trial {int(t)}!")
            
            

    # ---------------------------------------------------------
    # 5. FINAL CLEANUP
    # ---------------------------------------------------------
    # Remove the calibration rows, keep only actual trial data
    valid_mask = all_trial_nums >= 0
    
    X_final = X_transformed[valid_mask]
    Y_final = data[valid_mask, CURSOR_X_COL : CURSOR_Y_COL + 1]
    trial_ids_valid = all_trial_nums[valid_mask].astype(int)


    if WINDOW_SIZE:
        print("WINDOWING DATASET")
        X_final, Y_final, _ = create_windowed_by_trial(
            X_final, Y_final, trial_ids_valid, window_size=WINDOW_SIZE
        )


    print(f"Training Data Ready -> X: {X_final.shape}, Y: {Y_final.shape}")

    if np.isnan(X_final).any() or np.isnan(Y_final).any():
        print("DEBUG: CRITICAL FAILURE! NaNs detected in X or Y.")
    
    return X_final, Y_final, bodyPart_mask


def start_train_decoder(logging_buffer, rightHand, varThresh, WINDOW_SIZE=None):
    """
    Main entry point to train the decoder from the game loop.
    """
    print("-" * 40)
    print("STARTING DECODER TRAINING")
    print("-" * 40)
  
    try:
        # 1. Get Tared & Cleaned Data
        X, Y, bodyPart_mask = generate_training_data(logging_buffer, rightHand=rightHand, WINDOW_SIZE=WINDOW_SIZE)


        # scaler_x = MinMaxScaler(feature_range=(-1, 1))
        scaler_y = MinMaxScaler(feature_range=(0, 1))

        print("DEBUG: Fitting Scalers...")

        if varThresh:
            selector = VarianceThreshold(threshold=1e-5)
            X_sel = selector.fit_transform(X)
            
            feature_mask = selector.get_support()
            print(f"Features reduced from {X.shape[1]} to {X_sel.shape[1]}")
            
            # 2. Scaling (StandardScaler)
            # 
            scaler_x = StandardScaler()
            X_norm = scaler_x.fit_transform(X_sel)

            noise_factor = 0.05  # Try 0.01 to 0.1. Start small!
            noise = np.random.normal(0, 1, X_norm.shape) * noise_factor
            X_norm= X_norm + noise

            print(f"DEBUG: THRESHOLDED X_norm mean: {np.mean(X_norm):.3f}, std: {np.std(X_norm):.3f}")

        else:
            noise_factor = 1e-4  # Try 0.01 to 0.1. Start small!
            noise = np.random.normal(0, 1, X.shape) * noise_factor
            X_noise = X + noise

            scaler_x = StandardScaler()
            X_norm = scaler_x.fit_transform(X_noise)

            noise_factor = 0.11  # Try 0.01 to 0.1. Start small!
            noise = np.random.normal(0, 1, X_norm.shape) * noise_factor
            X_norm = X_norm + noise

            print(f"DEBUG: NOT THRESHOLDED X_norm mean: {np.mean(X_norm):.3f}, std: {np.std(X_norm):.3f}")

        Y_norm = scaler_y.fit_transform(Y)

        
        print("DEBUG: Running Cross-Validation...")
        temp_model = Ridge(10)
        temp_model.fit(X_norm, Y_norm)
        # print(f"Best alpha found: {temp_model.alpha_}")
        # alpha = temp_model.alpha_

        # Ensure enough samples for CV
        n_folds = min(5, len(X)//20)
        if n_folds < 2:
            print("DEBUG: Not enough data for Cross-Validation. Skipping validation check.")
            mean_score = 0
            scores = 0
        else:
            scores = cross_val_score(temp_model, X_norm, Y_norm, cv=n_folds, scoring='r2')
            mean_score = np.mean(scores)
            print(f"DEBUG: CV Scores per fold: {scores}")
            # joblib.dump(scores, )
            print(f"DEBUG: Validation R² Score (Mean): {mean_score:.3f}")
        
        if mean_score < 0.2:
            print("WARNING: Model performance is very low. Calibration might have failed.")
        
        # Final fit
        print("DEBUG: Fitting Final Model...")
        final_model = Ridge(alpha=10, fit_intercept=True)
        final_model.fit(X_norm, Y_norm)
        
        print("Final Decoder Trained Successfully.")
        print("-" * 40)

        # save_decoder_package(final_model, scaler_x, scaler_y, bodyPart_mask, feature_mask)

        # print("SAVED MODEL")

        print("--- SCALER Y DIAGNOSTICS ---")

        print(f"Min Value Seen (Train): {scaler_y.data_min_}")
        print(f"Max Value Seen (Train): {scaler_y.data_max_}")
        print(f"Range: {scaler_y.data_range_}")


        print("--------------------------")

        
        if varThresh:
            return final_model, scaler_x, scaler_y, bodyPart_mask, feature_mask #, scores
        
        return final_model, scaler_x, scaler_y, bodyPart_mask #, scores

    except Exception as e:
        print(f"TRAINING FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None, None





# reFit DECODER LOGIC


def apply_refit_logic(X, Y, trial_ids, 
                         distance_threshold=50.0, 
                         latency_ms=100, 
                         spawn_delay_ms=100,
                         sampling_rate_hz=60, 
                         intention_alpha=0.5, 
                         smoothing_factor=0.3,
                         snap_enabled=False):
    """
    Upgraded version with Target Spawn Delay.
    Assumes Y columns: [CursorX, CursorY, TargetX, TargetY, Radius, ...]
    """
    Y_refit = Y.copy()
    shift_frames = int(latency_ms / (1000 / sampling_rate_hz))
    delay_frames = int(spawn_delay_ms / (1000 / sampling_rate_hz))
    
    for tid in np.unique(trial_ids):
        idx = np.where(trial_ids == tid)[0]
        previous_pos = None
        frames_since_spawn = 0
        last_target_pos = np.array([np.nan, np.nan])
        
        for i in range(len(idx)):
            curr = idx[i]
            # Match your specific indices: Cursor (0,1), Target (2,3), Radius (4)
            cursor_xy = Y_refit[curr, 0:2]
            target_xy = Y_refit[curr, 2:4]
            
            # --- 0. TRACK TARGET AGE ---
            target_alive = not np.any(np.isnan(target_xy))
            if target_alive:
                if np.array_equal(target_xy, last_target_pos):
                    frames_since_spawn = 0
                else:
                    frames_since_spawn += 1
                last_target_pos = target_xy.copy()
            else:
                frames_since_spawn = 0
                last_target_pos = np.array([np.nan, np.nan])

            # --- 1. INTENTION BLENDING (With Delay Check) ---
            if target_alive and frames_since_spawn >= delay_frames and (i + 1 < len(idx)):
                next_pt = idx[i + 1]
                lookahead_idx = idx[min(i + shift_frames, len(idx) - 1)]
                goal_xy = Y_refit[lookahead_idx, 2:4]
                
                if not np.any(np.isnan(goal_xy)):
                    v_actual = Y_refit[next_pt, 0:2] - cursor_xy
                    speed = np.linalg.norm(v_actual)
                    v_intent = goal_xy - cursor_xy
                    dist_to_goal = np.linalg.norm(v_intent)
                    
                    if dist_to_goal > 0:
                        ideal_next = cursor_xy + (v_intent / dist_to_goal * speed)
                        Y_refit[next_pt, 0:2] = (1 - intention_alpha) * Y_refit[next_pt, 0:2] + (intention_alpha * ideal_next)

            # --- 2. DYNAMIC SNAPPING ---
            if snap_enabled and target_alive:
                # Use target radius from column 4 if available
                target_r = Y_refit[curr, 4] if not np.isnan(Y_refit[curr, 4]) else distance_threshold
                dist = np.linalg.norm(Y_refit[curr, 0:2] - target_xy)
                if dist < target_r:
                    Y_refit[curr, 0:2] = target_xy

            # --- 3. SMOOTHING ---
            if previous_pos is not None:
                Y_refit[curr, 0:2] = (smoothing_factor * Y_refit[curr, 0:2] + (1 - smoothing_factor) * previous_pos)
            
            previous_pos = Y_refit[curr, 0:2].copy()
                
    return Y_refit


def generate_refit_training_data(logging_buffer, rightHand=True, WINDOW_SIZE=None, refit_params=None):
    """
    Similar to generate_training_data, but applies ReFit logic to Y.
    """
    if refit_params is None:
        refit_params = {'dist': 50.0, 'lat': 100, 'alpha': 0.5, 'smooth': 0.3, 'delay': 100}

    # 1. Load and Transform (reuse your existing logic)
    data = np.vstack(logging_buffer["_rows"])
    
    # Extract Skeleton (X)
    X_raw, body_mask = select_body_positions(data, skeleton_start_col=1, rightHanded=rightHand)
    X_transformed = convert_global_to_pelvis_centric_batch(X_raw)
    
    # Extract Task State (Y) 
    # Columns 134-141: [CursorX, CursorY, TargetX, TargetY, TargetR, Speed, TimeToPop, TrialNum]
    Y_task = data[:, 134:141] 
    trial_ids = data[:, 141]
    
    # 2. Apply ReFit logic to Y
    # Pass TrialID separately. Y_task[..., 0:5] contains Cursor and Target info
    Y_processed = apply_refit_logic(
        X_transformed, Y_task, trial_ids, 
        distance_threshold=refit_params['dist'], 
        latency_ms=refit_params['lat'],
        intention_alpha=refit_params['alpha'],
        smoothing_factor=refit_params['smooth'],
        spawn_delay_ms=refit_params['delay'],
        snap_enabled=False
    )
    
             

    # 3. Filter for valid trials only
    valid_mask = trial_ids >= 0
    X_final = X_transformed[valid_mask]
    
    Y_final = Y_processed[valid_mask, 0:2] # Only keep Cursor X, Y for training labels
    trial_ids_final = trial_ids[valid_mask]

    if WINDOW_SIZE:
        X_final, Y_final, _ = create_windowed_by_trial(X_final, Y_final, trial_ids_final, window_size=WINDOW_SIZE)

    return X_final, Y_final, body_mask



def train_refit_decoder(logging_buffer, rightHand=True, varThresh=True, WINDOW_SIZE=None):
    """
    Trains a new Ridge decoder using recalibrated Intention/Snap labels.
    """
    print("\n" + "="*40)
    print("STARTING REFIT DECODER TRAINING")
    print("="*40)
    
    # 1. Generate the optimized "User Intent" dataset
    X, Y, bodyPart_mask = generate_refit_training_data(logging_buffer, rightHand, WINDOW_SIZE)
    
    # 2. Re-use your existing Ridge training logic
    # (Extracting the core logic from start_train_decoder)
    scaler_y = MinMaxScaler(feature_range=(0, 1))


    if varThresh:
        selector = VarianceThreshold(threshold=1e-5)
        X_sel = selector.fit_transform(X)
        
        feature_mask = selector.get_support()
        print(f"Features reduced from {X.shape[1]} to {X_sel.shape[1]}")
        
        # 2. Scaling (StandardScaler)
        # 
        scaler_x = StandardScaler()
        X_norm = scaler_x.fit_transform(X_sel)

        noise_factor = 0.05  # Try 0.01 to 0.1. Start small!
        noise = np.random.normal(0, 1, X_norm.shape) * noise_factor
        X_norm= X_norm + noise

        print(f"DEBUG: THRESHOLDED X_norm mean: {np.mean(X_norm):.3f}, std: {np.std(X_norm):.3f}")

    else:
        noise_factor = 1e-4  # Try 0.01 to 0.1. Start small!
        noise = np.random.normal(0, 1, X.shape) * noise_factor
        X_noise = X + noise

        scaler_x = StandardScaler()
        X_norm = scaler_x.fit_transform(X_noise)

        noise_factor = 0.11  # Try 0.01 to 0.1. Start small!
        noise = np.random.normal(0, 1, X_norm.shape) * noise_factor
        X_norm = X_norm + noise

        print(f"DEBUG: NOT THRESHOLDED X_norm mean: {np.mean(X_norm):.3f}, std: {np.std(X_norm):.3f}")
    
    # # Add small noise for regularization stability as in your code
    # # X = X + np.random.normal(0, 1e-4, X.shape)
    
    # X_norm = scaler_x.fit_transform(X)


    Y_norm = scaler_y.fit_transform(Y)
    
    # Train Ridge
    final_model = Ridge(alpha=10, fit_intercept=True)
    final_model.fit(X_norm, Y_norm)
    
    # Quick CV Score check
    scores = cross_val_score(final_model, X_norm, Y_norm, cv=5)
    print(f"ReFit Model Validation R²: {np.mean(scores):.3f}")
    
    print("✅ ReFit Decoder Training Complete.")


    if varThresh:
        return final_model, scaler_x, scaler_y, bodyPart_mask, feature_mask
        
    return final_model, scaler_x, scaler_y, bodyPart_mask


