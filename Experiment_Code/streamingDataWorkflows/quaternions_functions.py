"""
A class to hold position and quarternion data: The code for manipulating
quaternions is derived from: https://www.meccanismocomplesso.org/en/hamiltons-quaternions-and-3d-rotation-with-python/
"""

import matplotlib.pyplot as plt
import numpy as np

def q_convert(q):
    qx, qy, qz, qw = q[:4]
    return np.array([qw, qx, qy, qz], dtype=float)


def q_conjugate(q):
    w, x, y, z = q
    return [w, -x, -y, -z]


def qv_mult(q1, v1):
    q2 = [0.0, v1[0], v1[1],v1[2]]
    return q_mult(q_mult(q1, q2), q_conjugate(q1))[1:]

def q_mult(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
    return np.array((w, x, y, z))

def q_normalise(q):
    return q / np.linalg.norm(q)

def q_rel(q_a, q_b):
    return q_mult(q_normalise(q_b), q_conjugate(q_normalise(q_a)))







def quat_to_axis_angle(q):
    """
    q: (w,x,y,z) normalized (will normalize if not).
    Returns axis (3,), angle (radians).
    """
    q = q_normalise(q)
    w, x, y, z = q
    # Clamp w to [-1, 1] to avoid numerical issues with arccos
    w = np.clip(w, -1.0, 1.0)
    angle = 2.0 * np.arctan2(np.linalg.norm([x, y, z]), w)  # in [0, 2π]
    # Handle the axis
    v = np.array([x, y, z], dtype=float)
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-12:
        # Pure identity rotation: undefined axis — pick any
        axis = np.array([1.0, 0.0, 0.0])
        angle = 0.0
    else:
        axis = v / v_norm
    # Map angle to [0, π]; axis-angle typically uses [0, π]
    if angle > np.pi:
        # Flip to equivalent representation: angle' = 2π - angle, axis' = -axis
        angle = 2*np.pi - angle
        axis = -axis
    return axis, angle

def plot_quaternion_axes(quats, length_mode="angle", deg_labels=True,
                         show_sphere=True, axis_equal=True,
                         q_format="wxyz", figsize=(7,7)):
    """
    quats: array-like of shape (4,) or (N,4) or pandas DataFrame with 4 columns.
    length_mode: "angle" (arrow length = angle in radians),
                 "unit" (unit-length arrows),
                 or a float (fixed length).
    q_format: "wxyz" (default) or "xyzw".
    """
    quats = np.asarray(quats)
    if quats.ndim == 1:
        quats = quats.reshape(1, -1)
    if quats.shape[1] != 4:
        raise ValueError("Each quaternion must have 4 components.")
    if q_format == "xyzw":
        quats = quats[:, [3,0,1,2]]  # reorder to (w,x,y,z)

    # Convert to axis-angle lists
    axes = []
    angles = []
    for q in quats:
        a, ang = quat_to_axis_angle(q)
        axes.append(a)
        angles.append(ang)
    axes = np.vstack(axes)
    angles = np.asarray(angles)

    # Arrow lengths
    if length_mode == "angle":
        lengths = angles  # radians (0..π)
    elif length_mode == "unit":
        lengths = np.ones_like(angles)
    elif isinstance(length_mode, (int, float)):
        lengths = np.full_like(angles, float(length_mode))
    else:
        raise ValueError("length_mode must be 'angle', 'unit', or a number.")

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Optional: unit sphere for reference
    if show_sphere:
        u = np.linspace(0, 2*np.pi, 60)
        v = np.linspace(0, np.pi, 30)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(xs, ys, zs, linewidth=0.3, alpha=0.3)

    # Plot arrows from origin along axis with chosen length
    for i, (axis_vec, L, ang) in enumerate(zip(axes, lengths, angles)):
        dx, dy, dz = axis_vec * L
        ax.quiver(0, 0, 0, dx, dy, dz, arrow_length_ratio=0.12, linewidth=2)
        if deg_labels:
            ang_deg = np.degrees(ang)
            ax.text(dx, dy, dz, f"{ang_deg:.1f}°", fontsize=9)

    # Aesthetics
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title("Quaternion Axis (direction) & Rotation Magnitude (arrow length)")
    max_len = max(1.0, np.max(lengths))
    lim = 1.2 * max_len
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    if axis_equal:
        # equal aspect
        ranges = np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
        spans = ranges[:,1] - ranges[:,0]
        centers = np.mean(ranges, axis=1)
        maxspan = spans.max()
        new_limits = np.column_stack([centers - maxspan/2, centers + maxspan/2])
        ax.set_xlim(new_limits[0]); ax.set_ylim(new_limits[1]); ax.set_zlim(new_limits[2])
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    w = np.pi/2           # degree of rotation
    v_axis = [0,1,0]        # axis of rotation
    v_norm = v_axis / np.linalg.norm(v_axis)        # normalises axis so that it rotates point onto a unit sphere
    quat1 = np.array((np.cos(w/2), v_norm[0]*np.sin(w/2), v_norm[1]*np.sin(w/2), v_norm[2]*np.sin(w/2)))  # quaternion representing rotation
    quat1 = q_normalise(quat1*2)



    w2 = np.pi
    v2_axis = [1,0,0]        # axis of rotation
    v2_norm = v2_axis / np.linalg.norm(v2_axis) 
    quat2 = np.array((np.cos(w2/2),v2_norm[0]*np.sin(w2/2),v2_norm[1]*np.sin(w2/2),v2_norm[2]*np.sin(w2/2)))


    # quat1 = q_normalise([1,4,2,3])
    # quat2 = q_normalise([5,-1,9,1])

    # quat1 = [.1,.4,.2,.3]
    # quat2 = [.5,-.1,.9,.1]

    

    relq = q_rel(quat1, quat2)
    print(relq)

    v = np.array([1,0,0])
    vR = qv_mult(quat1, v)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # ax.quiver(0,0,0, v[0],v[1],v[2],color = 'b')
    # ax.quiver(0,0,0, vR[0],vR[1],vR[2],color = 'r')
    # ax.quiver(0,0,0, v_axis[0],v_axis[1],v_axis[2],color = 'g')



    ax.quiver(0, 0, 0, quat1[1],quat1[2],quat1[3],color = 'b')
    ax.quiver(0, 0, 0,quat2[1],quat2[2],quat2[3] ,color='r')
    ax.quiver(0, 0, 0,relq[1],relq[2],relq[3] ,color='g')



    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])
    plt.show()
