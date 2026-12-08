import numpy as np
from scipy.spatial.transform import Rotation as R

def quat_inv(q):
    """Invert quaternion q = [qx, qy, qz, qw] (for unit quaternions)."""
    q = np.asarray(q, dtype=float)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)

def quat_inv_vectorised(q):
    """
    Invert quaternion q = [x, y, z, w]
    Vectorized: Works for shape (4,) or (N, 4) or (N, S, 4)
    """
    # Create a copy so we don't modify the original data
    qi = q.copy()
    
    # Invert the x, y, z components (first 3 columns)
    # The '...' means "all previous dimensions"
    qi[..., :3] *= -1.0
    
    return qi

def quat_to_rotmat_single(q):
    """Quaternion [qx,qy,qz,qw] → 3x3 rotation matrix."""
    q = np.asarray(q, dtype=float)
    x, y, z, w = q
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    R = np.empty((3, 3), dtype=float)
    R[0, 0] = 1 - 2*(yy + zz)
    R[0, 1] = 2*(xy - wz)
    R[0, 2] = 2*(xz + wy)

    R[1, 0] = 2*(xy + wz)
    R[1, 1] = 1 - 2*(xx + zz)
    R[1, 2] = 2*(yz - wx)

    R[2, 0] = 2*(xz - wy)
    R[2, 1] = 2*(yz + wx)
    R[2, 2] = 1 - 2*(xx + yy)

    return R

def quat_mul_single(q1, q2):
    """Hamilton product q1 ⊗ q2 for two [qx,qy,qz,qw] quats."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2

    return np.array([x, y, z, w], dtype=float)

def quat_mul_vectorised(q1, q2):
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


def convert_global_to_pelvis_centric(skel_global):
    """
    Expects skel_global to be a flat array of shape (N*7, )
    Format: [qx, qy, qz, qw, px, py, pz, ...]
    """
    # 1. Reshape to (Num_Joints, 7) for easier manipulation
    #    Use .copy() to ensure we don't modify the original buffer
    skel_reshaped = skel_global.reshape(-1, 7).copy()
    
    # 2. Extract Pelvis (Index 0)
    pelvis_quat = skel_reshaped[0, 0:4]  # [qx, qy, qz, qw]
    pelvis_pos  = skel_reshaped[0, 4:7]  # [px, py, pz]

    # 3. Create the Inverse Rotation from Pelvis
    #    (This un-rotates the world so the pelvis aligns with identity)
    r_pelvis = R.from_quat(pelvis_quat)
    r_inv = r_pelvis.inv()

    # 4. Transform Positions
    #    (Calculate difference from pelvis, THEN rotate)
    all_pos = skel_reshaped[:, 4:7]
    relative_pos = all_pos - pelvis_pos  # <--- THIS WAS MISSING
    
    # Apply rotation to all position vectors at once
    skel_reshaped[:, 4:7] = r_inv.apply(relative_pos)

    # 5. Transform Orientations
    #    (Multiply inverse pelvis rotation by local rotation)
    #    Q_new = Q_inv_pelvis * Q_old
    all_quats = skel_reshaped[:, 0:4]
    r_all = R.from_quat(all_quats)
    
    # Compose rotations
    r_new = r_inv * r_all
    skel_reshaped[:, 0:4] = r_new.as_quat()

    # 6. Flatten back to (133,)
    return skel_reshaped.flatten()




def average_quaternions_and_positions(data):
    """
    Averages a sequence of body segments.
    Handles both single frame (133,) or multiple frames (Frames, 133).
    
    Returns: (133,) flattened neutral pose
    """
    # 1. Handle Single Frame Input
    # If input is 1D (133,), reshape to (1, 133) for consistent processing
    data_in = np.atleast_2d(data)
    
    n_frames, n_cols = data_in.shape
    n_segments = n_cols // 7
    
    # Reshape to (Frames, Segments, 7)
    data_reshaped = data_in.reshape(n_frames, n_segments, 7).copy()
    
    quats = data_reshaped[..., :4]  # (Frames, Segments, 4)
    pos   = data_reshaped[..., 4:]  # (Frames, Segments, 3)

    # --- 1. Align Quaternions (Handle Double Cover) ---
    # Only necessary if we actually have multiple frames to average
    if n_frames > 1:
        # q_ref shape: (1, Segments, 4)
        q_ref = quats[0:1, :, :] 
        
        # Compute dot products: sum(q_i * q_ref) -> (Frames, Segments)
        dots = np.sum(quats * q_ref, axis=-1)
        
        # Sign mask
        signs = np.sign(dots)
        signs[signs == 0] = 1
        
        # Apply signs
        quats_aligned = quats * signs[..., np.newaxis]
    else:
        # If 1 frame, no alignment needed
        quats_aligned = quats

    # --- 2. Average and Normalize ---
    q_avg = np.mean(quats_aligned, axis=0) # (Segments, 4)
    
    # Normalize
    norm = np.linalg.norm(q_avg, axis=-1, keepdims=True)
    q_avg = q_avg / np.where(norm == 0, 1, norm)

    # --- 3. Average Positions ---
    p_avg = np.mean(pos, axis=0) # (Segments, 3)

    # --- 4. Flatten back to (133,) ---
    neutral_pose = np.concatenate([q_avg, p_avg], axis=-1).flatten()
    
    return neutral_pose


def remove_bias(data, bias):
    """
    Removes neutral bias from data.
    Handles:
      - data: (133,) or (Frames, 133)
      - bias: (133,)
      
    Returns: Same shape as input 'data' ((133,) or (Frames, 133))
    """
    # 1. Detect Input Shape
    input_is_1d = (data.ndim == 1)
    
    # Ensure Data is (Frames, 133)
    data_in = np.atleast_2d(data)
    
    # Ensure Bias is broadcastable
    # We assume bias is always (133,) or (1, 133)
    
    n_frames, n_cols = data_in.shape
    n_segments = n_cols // 7
    
    # Reshape Data: (Frames, Segments, 7)
    data_reshaped = data_in.reshape(n_frames, n_segments, 7)
    
    # Reshape Bias: (1, Segments, 7) for broadcasting
    bias_reshaped = bias.reshape(1, n_segments, 7)
    
    # Allocate output
    result = np.zeros_like(data_reshaped)
    
    # --- 1. HANDLE POSITIONS ---
    # (Frames, Seg, 3) - (1, Seg, 3) -> Broadcasts automatically
    result[..., 4:] = data_reshaped[..., 4:] - bias_reshaped[..., 4:]
    
    # --- 2. HANDLE ROTATIONS ---
    q_data = data_reshaped[..., :4]  # (Frames, Segments, 4)
    q_bias = bias_reshaped[..., :4]  # (1, Segments, 4)
    
    # Inverse of Bias
    q_bias_inv = quat_inv_vectorised(q_bias)    # (1, Segments, 4)
    
    # Relative Rotation: q_bias_inv * q_data
    # quat_mul typically supports broadcasting (1,...) against (N,...)
    # If your quat_mul doesn't support broadcasting, explicitly repeat q_bias_inv here.
    q_centered = quat_mul_vectorised(q_bias_inv, q_data)
    norm = np.linalg.norm(q_centered, axis=-1, keepdims=True)
    q_centered = q_centered / np.where(norm == 0, 1, norm)
    
    result[..., :4] = q_centered
    
    # Flatten back to (Frames, 133)
    output = result.reshape(n_frames, n_cols)
    
    # If input was 1D, return 1D to maintain consistency
    if input_is_1d:
        return output.flatten()
    
    return output