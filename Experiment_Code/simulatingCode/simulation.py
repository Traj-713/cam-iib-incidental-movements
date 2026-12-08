import numpy as np
import time
from multiprocessing import shared_memory

# file_name = "local_test"
# filepath = f"/Users/Alex/Desktop/IIB_Project/my_code/testData/{file_name}.npy"
filepath = "/Users/Alex/Desktop/IIB_Project/my_code/testData/First_Baselines/reach_moving.npy"

filepath = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData_copy/10TRIALS_WIN_VARTHRESH_20260129-163111/participant_data.npy"
# FILE_NAME = "Pilot_C_20260130-132657/participant_data"
# FILE_NAME =""
# filepath = "/Users/Alex/Desktop/IIB_Project/my_code/testData/local_test5.npy"
# filepath = "/Users/Alex/Desktop/IIB_Project/my_code/testData/Bent_arm.npy"

# filepath = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MC_Test_1_20260206-173515/participant_data.npy"
# filepath = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MC_Test_1_20260206-173515/participant_data.npy"
# filepath = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MVr_Test_1_20260312-163233/participant_data.npy"
# filepath="/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/HBr_Test_1_20260310-174044/participant_data.npy"
# filepath="/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/AAr_Test_1_20260413-112729/participant_data.npy"

# --- skeleton body parts ---
bodyParts = ['Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
             'LShoulder', 'LUArm', 'LFArm', 'LHand',
             'RShoulder', 'RUArm', 'RFArm', 'RHand',
             'LThigh', 'LShin', 'LFoot',
             'RThigh', 'RShin', 'RFoot']

# --- task variable names ---
try:
    taskData = ["ControlBall_pos", "ControlBall_RAW_pos", "Target_pos", "Target_radius", "Target_speed", "Time_to_Pop"]
except:
    taskData = ["ControlBall_pos", "Target_pos", "Target_radius", "Target_speed", "Time_to_Pop"]

# --- ADDED: how many values per body part (x, y, z, qx, qy, qz, qw) ---
SKELETON_VARS_PER_BODY_PART = 7

# Attempt to find and delete the existing memory block if it exists
try:
    existing_shm = shared_memory.SharedMemory(name='Screen_SHM')
    existing_shm.close()
    existing_shm.unlink()
    print("Cleaned up old shared memory.")
except FileNotFoundError:
    pass # No existing memory found, which is fine


def stream_npy_to_shared_memory(filepath):
    """
    Streams data from a NumPy file into shared memory at the original frame rate.
    Shared memory blocks:
        skeleton_shm : len(bodyParts) * SKELETON_VARS_PER_BODY_PART float64
        task_shm     : len(taskData) float64
        screen_shm   : remaining columns float64
        time_shm     : 1 float64

    Array column order: [time | skeleton data | task data | screen data]
    """

    # Load npy data
    data = np.load(filepath)

    n_bodyparts = len(bodyParts)
    n_task_vars = len(taskData)
    n_skeleton_vals = n_bodyparts * SKELETON_VARS_PER_BODY_PART

    # Column boundaries based on lists and declared order
    IDX_TIME = 0

    IDX_SKELETON_START = 1
    IDX_SKELETON_END = IDX_SKELETON_START + n_skeleton_vals

    IDX_TASK_START = IDX_SKELETON_END
    IDX_TASK_END = IDX_TASK_START + n_task_vars

    IDX_SCREEN_START = IDX_TASK_END
    n_screen_vals = data.shape[1] - IDX_SCREEN_START

    # Basic sanity checks
    if IDX_SCREEN_START > data.shape[1]:
        raise ValueError("Calculated indices exceed number of columns in data.")
    if n_screen_vals <= 0:
        raise ValueError("No columns left for screen data; check file format and lists.")

    timestamps = data[:, IDX_TIME]
    dt = np.diff(timestamps, prepend=timestamps[0])
    dt = np.clip(dt, 0, None)  # prevent negative sleeps

    # Create shared memory buffers sized from the lists
    shm_skeleton = shared_memory.SharedMemory(
        create=True,
        size=n_skeleton_vals * 8,
        name="Skeleton_SHM"
    )
    shm_task = shared_memory.SharedMemory(
        create=True,
        size=n_task_vars * 8,
        name="Task_SHM"
    )
    shm_screen = shared_memory.SharedMemory(
        create=True,
        size=n_screen_vals * 8,
        name="Screen_SHM"
    )
    shm_time = shared_memory.SharedMemory(
        create=True,
        size=1 * 8,
        name="Time_SHM"
    )

    skeleton_buf = np.ndarray((n_skeleton_vals,), dtype=np.float64, buffer=shm_skeleton.buf)
    task_buf     = np.ndarray((n_task_vars,),    dtype=np.float64, buffer=shm_task.buf)
    screen_buf   = np.ndarray((n_screen_vals,),  dtype=np.float64, buffer=shm_screen.buf)
    time_buf     = np.ndarray((1,),              dtype=np.float64, buffer=shm_time.buf)

    print("Shared memory created:")
    print(f"  Skeleton_SHM  ({n_skeleton_vals} floats = {n_bodyparts} body parts × {SKELETON_VARS_PER_BODY_PART})")
    print(f"  Task_SHM      ({n_task_vars} floats = len(taskData))")
    print(f"  Screen_SHM    ({n_screen_vals} floats = remaining columns)")
    print("  Time_SHM      (1 float)")
    print("Waiting to stream...")

    # Stream the frames (time, skeleton, task, screen)
    for i in range(len(data)):
        frame = data[i]

        time_buf[:]     = frame[IDX_TIME]
        skeleton_buf[:] = frame[IDX_SKELETON_START:IDX_SKELETON_END]
        # print(skeleton_buf)
        task_buf[:]     = frame[IDX_TASK_START:IDX_TASK_END]
        screen_buf[:]   = frame[IDX_SCREEN_START:IDX_SCREEN_START + n_screen_vals]

        time.sleep(dt[i])  # match original framerate
        print(dt)

    print("Streaming completed.")


if __name__ == "__main__":
    stream_npy_to_shared_memory(filepath)
