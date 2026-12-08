import numpy as np
from multiprocessing import shared_memory
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import datetime
# ---- Skeleton layout -------------------------------------------------

BODY_PARTS = [
    'Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
    'LShoulder', 'LUArm', 'LFArm', 'LHand',
    'RShoulder', 'RUArm', 'RFArm', 'RHand',
    'LThigh', 'LShin', 'LFoot',
    'RThigh', 'RShin', 'RFoot'
]

BONES = [
    ('Pelvis', 'Ab'),
    ('Ab', 'Chest'),
    ('Chest', 'Neck'),
    ('Neck', 'Head'),

    ('Chest', 'LShoulder'),
    ('LShoulder', 'LUArm'),
    ('LUArm', 'LFArm'),
    ('LFArm', 'LHand'),

    ('Chest', 'RShoulder'),
    ('RShoulder', 'RUArm'),
    ('RUArm', 'RFArm'),
    ('RFArm', 'RHand'),

    ('Pelvis', 'LThigh'),
    ('LThigh', 'LShin'),
    ('LShin', 'LFoot'),

    ('Pelvis', 'RThigh'),
    ('RThigh', 'RShin'),
    ('RShin', 'RFoot'),
]

N_PARTS = len(BODY_PARTS)
print(N_PARTS)
STATE_FIELDS_PER_PART = 7  # qx,qy,qz,qw,px,py,pz



def unix_to_hhmmss_ms(t):
    dt = datetime.datetime.utcfromtimestamp(t)
    ms = int((t - int(t)) * 1000)
    return dt.strftime(f"%H:%M:%S.") + f"{ms:03d}"


# ---- Quaternion utilities --------------------------------------------

def quat_to_rotmat(q):
    """
    Convert quaternion [qx,qy,qz,qw] to 3x3 rotation matrix.
    Assumes q is unit or close to unit.
    """
    x, y, z, w = q  # stored as qx,qy,qz,qw
    n = np.sqrt(w*w + x*x + y*y + z*z)
    if n == 0:
        return np.eye(3)
    w /= n
    x /= n
    y /= n
    z /= n

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    R = np.array([
        [1 - 2 * (yy + zz),     2 * (xy - wz),         2 * (xz + wy)],
        [2 * (xy + wz),         1 - 2 * (xx + zz),     2 * (yz - wx)],
        [2 * (xz - wy),         2 * (yz + wx),         1 - 2 * (xx + yy)]
    ])
    return R


def parse_skeleton_buffer(buf):
    """
    buf: 1D array of length 133 from shared memory.
    Returns:
        positions: dict part -> (3,)
        quats:     dict part -> (4,) [qx,qy,qz,qw]
    """
    positions = {}
    quats = {}

    for i, part in enumerate(BODY_PARTS):
        base = i * STATE_FIELDS_PER_PART
        q = np.array(buf[base:base+4], dtype=float)
        p = np.array(buf[base+4:base+7], dtype=float)
        quats[part] = q
        positions[part] = p

    return positions, quats


# ---- Animation setup -------------------------------------------------

def create_skeleton_animation():
    # Attach to shared memory: skeleton + time
    shm_skel = shared_memory.SharedMemory(name="Skeleton_SHM")
    skel_buf = np.ndarray((N_PARTS * STATE_FIELDS_PER_PART,),
                          dtype=np.float64,
                          buffer=shm_skel.buf)

    shm_time = shared_memory.SharedMemory(name="Time_SHM")
    time_buf = np.ndarray((1,), dtype=np.float64, buffer=shm_time.buf)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    fig.suptitle("3D Skeleton with Joint Axes (from shared memory)")

    # Initial data
    positions, quats = parse_skeleton_buffer(skel_buf)
    joint_xyz = np.array([positions[p] for p in BODY_PARTS])

    # Scatter for joints
    joints_scatter = ax.scatter(
        joint_xyz[:, 0],
        joint_xyz[:, 1],
        joint_xyz[:, 2],
        s=20
    )

    # Bones
    bone_segments = []
    for a, b in BONES:
        pa = positions[a]
        pb = positions[b]
        bone_segments.append([pa, pb])
    bones_collection = Line3DCollection(bone_segments, linewidths=2)
    ax.add_collection3d(bones_collection)

    # Axes at each joint
    axis_length = 0.05  # adjust to taste
    x_segments = []
    y_segments = []
    z_segments = []

    for part in BODY_PARTS:
        p = positions[part]
        R = quat_to_rotmat(quats[part])
        ex = p + axis_length * R[:, 0]
        ey = p + axis_length * R[:, 1]
        ez = p + axis_length * R[:, 2]
        x_segments.append([p, ex])
        y_segments.append([p, ey])
        z_segments.append([p, ez])

    axes_x_collection = Line3DCollection(x_segments, linewidths=1)
    axes_y_collection = Line3DCollection(y_segments, linewidths=1)
    axes_z_collection = Line3DCollection(z_segments, linewidths=1)

    ax.add_collection3d(axes_x_collection)
    ax.add_collection3d(axes_y_collection)
    ax.add_collection3d(axes_z_collection)

    # Time overlay text (top-left in axes coords)
    time_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)

    # Initial view limits (will be updated each frame anyway)
    def update_axes_limits(all_pts):
        # Track skeleton as it moves: limits follow the current bounding box
        xmin, ymin, zmin = all_pts.min(axis=0)
        xmax, ymax, zmax = all_pts.max(axis=0)

        # Padding
        pad = 0.1
        ax.set_xlim([xmin - pad, xmax + pad])
        ax.set_ylim([ymin - pad, ymax + pad])
        ax.set_zlim([zmin - pad, zmax + pad])

    update_axes_limits(joint_xyz)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Animation update function
    def update(frame):
        # Read latest data from shared memory
        positions, quats = parse_skeleton_buffer(skel_buf)
        joint_xyz = np.array([positions[p] for p in BODY_PARTS])

        # Update scatter
        joints_scatter._offsets3d = (
            joint_xyz[:, 0],
            joint_xyz[:, 1],
            joint_xyz[:, 2]
        )

        # Update bones
        bone_segments = []
        for a, b in BONES:
            pa = positions[a]
            pb = positions[b]
            bone_segments.append([pa, pb])
        bones_collection.set_segments(bone_segments)

        # Update local axes
        x_segments = []
        y_segments = []
        z_segments = []
        for part in BODY_PARTS:
            p = positions[part]
            R = quat_to_rotmat(quats[part])

            ex = p + axis_length * R[:, 0]
            ey = p + axis_length * R[:, 1]
            ez = p + axis_length * R[:, 2]

            x_segments.append([p, ex])
            y_segments.append([p, ey])
            z_segments.append([p, ez])

        axes_x_collection.set_segments(x_segments)
        axes_y_collection.set_segments(z_segments)  # (oops) -> fix: y then z
        axes_y_collection.set_segments(y_segments)
        axes_z_collection.set_segments(z_segments)

        # Update axes limits so the view tracks the skeleton
        update_axes_limits(joint_xyz)

        # Update time text

        t = float(time_buf[0])
        hms_ms = unix_to_hhmmss_ms(t)
        time_text.set_text(f"time = {hms_ms}")

        return (joints_scatter,
                bones_collection,
                axes_x_collection,
                axes_y_collection,
                axes_z_collection,
                time_text)

    anim = FuncAnimation(
        fig,
        update,
        interval=30,   # ms
        blit=False
    )

    plt.show()

    # Cleanup
    shm_skel.close()
    shm_time.close()


if __name__ == "__main__":
    create_skeleton_animation()
