"""
Single-file NPY replay + Pygame visualiser (NO shared memory)

Controls:
  SPACE         : play/pause
  , (comma)     : step back 1 frame (paused recommended)
  . (period)    : step forward 1 frame
  LEFT / RIGHT  : seek -1s / +1s
  B / F         : seek -5s / +5s
  HOME / END    : jump to start / end
  - / =         : slow down / speed up playback (0.25x .. 8x)
  R             : reset calibration + filters at current frame
  ESC           : quit
"""

import sys
import time
import pygame
import numpy as np
import joblib
from collections import deque

from Kalman_filter import Kalman2DConstantVelocity

sys.path.insert(0, "/Users/Alex/Desktop/IIB_Project/my_code_2/")
from game_experiment.filter_skelbuf import (
    convert_global_to_pelvis_centric,
    average_quaternions_and_positions,
    remove_bias,  # optional
)

# ----------------------------- Config -----------------------------

FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MC_Test_2_20260206-175151/participant_data.npy"
# FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MC_Test_1_20260206-173515/participant_data.npy"
FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/VL_Test_1_20260210-180838/participant_data.npy"
FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/HBr_Test_1_20260310-174044/participant_data.npy"
FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MWl_Test_1_20260227-174859/participant_data.npy"

FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MWl_Test_1_20260227-174859"
FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/experimentData/MVr_Test_1_20260312-163233"
FILEPATH= "/Users/Alex/Desktop/IIB_Project/my_code_2/MainData/P05_r2_20260311-110916"

PARTICIPANT_FILEPATH = FILEPATH + "/participant_data.npy"
DECODER_PATH = FILEPATH + "/Decoder/decoder_package.pkl"

bodyParts = [
    "Pelvis", "Ab", "Chest", "Neck", "Head",
    "LShoulder", "LUArm", "LFArm", "LHand",
    "RShoulder", "RUArm", "RFArm", "RHand",
    "LThigh", "LShin", "LFoot",
    "RThigh", "RShin", "RFoot"
]
taskData = ["ControlBall_pos_x", "ControlBall_pos_y","ControlBall_pos_Rx", "ControlBall_pos_Ry", "Target_pos_x", "Target_pos_y", "Target_radius", "Target_speed", "Time_to_Pop", "Trial Number"]

SKELETON_VARS_PER_BODY_PART = 7  # [qx,qy,qz,qw, px,py,pz] or your chosen ordering

# Decoder assets
# MODEL_PATH = "decoders_testing/models/linear_model.pkl"
# SCALER_X_PATH = "decoders_testing/models/scaler_x.pkl"
# SCALER_Y_PATH = "decoders_testing/models/scaler_y.pkl"
# MASK_PATH = "decoders_testing/models/mask.pkl"
# FEATURE_MASK_PATH = "decoders_testing/models/feature_mask.npy"



pkg = joblib.load(DECODER_PATH)

model = pkg['model']
scaler_x = pkg['scaler_x']
scaler_y = pkg['scaler_y']
mask = pkg['body_mask']
feature_mask = pkg['feature_mask']

# Playback
PLAYBACK_SPEED_MIN = 0.25
PLAYBACK_SPEED_MAX = 8.0

# Filtering / smoothing
KF_DT = 1 / 120
kf = Kalman2DConstantVelocity(dt=KF_DT, process_var=200000, meas_var=1.0)
VEL_DAMP = 0.15

smoothing_alpha = 0.7
smoothing_alpha2 = 0.95

# Calibration
calibration_frames_needed = 20

# Visual config
MONITOR_INDEX = 1
SCALE_FACTOR = 0.8
MONITOR = True

GREY = (200, 200, 200)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
MAGENTA = (170, 68, 153)

CONTROL_RADIUS = 20
TARGET_RADIUS_DRAW = 60

WINDOW_SIZE = 3
WINDOWING = False
varianceThreshold = True

# ----------------------------- Data Player -----------------------------

class NpyReplay:
    """
    Loads the (T x D) array and provides time-synchronised playback
    with pause/seek/step controls.
    Expected columns: [time | skeleton | task | screen...]
    """

    def __init__(self, filepath: str, bodyparts: list[str], task_vars: list[str], vars_per_part: int = 7):
        self.data = np.load(filepath)
        if self.data.ndim != 2 or self.data.shape[0] < 2:
            raise ValueError("Expected a 2D array with at least 2 rows.")

        self.n_bodyparts = len(bodyparts)
        self.n_task_vars = len(task_vars)
        self.n_skeleton_vals = self.n_bodyparts * vars_per_part

        self.IDX_TIME = 0
        self.IDX_SKELETON_START = 1
        self.IDX_SKELETON_END = self.IDX_SKELETON_START + self.n_skeleton_vals
        self.IDX_TASK_START = self.IDX_SKELETON_END
        self.IDX_TASK_END = self.IDX_TASK_START + self.n_task_vars
        self.IDX_SCREEN_START = self.IDX_TASK_END

        if self.IDX_TASK_END > self.data.shape[1]:
            raise ValueError(
                f"Indexing exceeds data width. Need at least {self.IDX_TASK_END} cols, "
                f"but data has {self.data.shape[1]}."
            )

        self.timestamps = self.data[:, self.IDX_TIME].astype(float)
        # ensure non-decreasing (seek logic relies on it)
        if np.any(np.diff(self.timestamps) < 0):
            # still usable, but warn; you can sort if you want
            print("⚠️ Warning: timestamps are not non-decreasing (there are negative diffs).")

        self.idx = 0
        self.paused = False
        self.speed = 1.0

        # internal playback clock: we advance "virtual time" based on dt * speed
        self.virtual_time = float(self.timestamps[0])

    def clamp_idx(self):
        self.idx = int(np.clip(self.idx, 0, len(self.data) - 1))
        self.virtual_time = float(self.timestamps[self.idx])

    def set_speed(self, s: float):
        self.speed = float(np.clip(s, PLAYBACK_SPEED_MIN, PLAYBACK_SPEED_MAX))

    def toggle_pause(self):
        self.paused = not self.paused

    def step_frames(self, n: int):
        self.idx += int(n)
        self.clamp_idx()

    def seek_seconds(self, seconds: float):
        target_t = float(self.virtual_time + seconds)
        # find nearest index by timestamp
        # (searchsorted assumes sorted; works best when timestamps increasing)
        i = int(np.searchsorted(self.timestamps, target_t, side="left"))
        self.idx = int(np.clip(i, 0, len(self.data) - 1))
        self.virtual_time = float(self.timestamps[self.idx])

    def jump_start(self):
        self.idx = 0
        self.virtual_time = float(self.timestamps[0])

    def jump_end(self):
        self.idx = len(self.data) - 1
        self.virtual_time = float(self.timestamps[self.idx])

    def update(self, dt_real: float):
        """
        dt_real: seconds since last frame (from pygame clock)
        If playing, advance virtual_time by dt_real * speed, then move idx to match.
        """
        if self.paused:
            return

        self.virtual_time += float(dt_real) * float(self.speed)

        # Advance idx until timestamps[idx] >= virtual_time (or end)
        # Use while to catch up at high speeds / low fps.
        # Clamp at end.
        n = len(self.timestamps)
        while self.idx < n - 1 and self.timestamps[self.idx] < self.virtual_time:
            self.idx += 1

        if self.idx >= n - 1:
            self.idx = n - 1
            self.virtual_time = float(self.timestamps[self.idx])
            self.paused = True  # auto-pause at end

    def get_frame(self):
        frame = self.data[self.idx]
        t = float(frame[self.IDX_TIME])
        skel = frame[self.IDX_SKELETON_START:self.IDX_SKELETON_END].astype(np.float64, copy=False)
        task = frame[self.IDX_TASK_START:self.IDX_TASK_END].astype(np.float64, copy=False)
        screen = frame[self.IDX_SCREEN_START:].astype(np.float64, copy=False)  # unused here but available
        return t, skel, task, screen


# ----------------------------- Main -----------------------------

def main():
    # Load replay
    replay = NpyReplay(PARTICIPANT_FILEPATH, bodyParts, taskData, vars_per_part=SKELETON_VARS_PER_BODY_PART)

    # Load decoder assets
    # model = joblib.load(MODEL_PATH)
    # scaler_x = joblib.load(SCALER_X_PATH)
    # scaler_y = joblib.load(SCALER_Y_PATH)
    # mask = joblib.load(MASK_PATH)
    # feature_mask = np.load(FEATURE_MASK_PATH)

    # Pygame init
    pygame.init()
    clock = pygame.time.Clock()

    displays = pygame.display.get_desktop_sizes()
    if len(displays) > 1:
        WIDTH, HEIGHT = displays[min(MONITOR_INDEX, len(displays) - 1)]
    else:
        WIDTH, HEIGHT = displays[0]

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NPY Replay Viewer (no SHM)")

    font = pygame.font.SysFont(None, 22)

    BIG_R = (HEIGHT - 100) // 2
    CENTRE = np.array((WIDTH // 2, HEIGHT // 2 - 40))

    # State for smoothing
    prev_x, prev_y = 0.0, 0.0
    prev_x2, prev_y2 = 0.0, 0.0

    # Window buffer
    history_buffer = deque(maxlen=WINDOW_SIZE)

    # Calibration state
    calibration_buffer = []
    neutral_bias = None
    is_calibrating = True

    def reset_runtime_state():
        nonlocal prev_x, prev_y, prev_x2, prev_y2
        nonlocal calibration_buffer, neutral_bias, is_calibrating
        history_buffer.clear()
        prev_x, prev_y = 0.0, 0.0
        prev_x2, prev_y2 = 0.0, 0.0
        kf.x[:] = 0.0
        calibration_buffer = []
        neutral_bias = None
        is_calibrating = True

    reset_runtime_state()

    continuous_step_timer = 0
    STEP_DELAY = 0.05  # Seconds between steps when holding key (0.05 = 20 fps)

    running = True
    while running:
        dt_real = clock.tick(120) / 1000.0
        continuous_step_timer += dt_real

        # ---- 1. Single-Press Events ----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    replay.toggle_pause()
                # Remove K_PERIOD and K_COMMA from here to prevent double-stepping
                elif event.key == pygame.K_LEFT:
                    replay.paused = True
                    replay.seek_seconds(-1.0)
                elif event.key == pygame.K_RIGHT:
                    replay.paused = True
                    replay.seek_seconds(1.0)

                elif event.key == pygame.K_b:
                    replay.paused = True
                    replay.seek_seconds(-5.0)

                elif event.key == pygame.K_f:
                    replay.paused = True
                    replay.seek_seconds(5.0)

                elif event.key == pygame.K_HOME:
                    replay.paused = True
                    replay.jump_start()

                elif event.key == pygame.K_END:
                    replay.paused = True
                    replay.jump_end()

                elif event.key == pygame.K_MINUS:
                    replay.set_speed(replay.speed / 2.0)

                elif event.key == pygame.K_EQUALS:
                    replay.set_speed(replay.speed * 2.0)

                elif event.key == pygame.K_r:
                    # reset calibration/filters at current position
                    reset_runtime_state()
        # ---- 2. Continuous Hold Logic ----
        keys = pygame.key.get_pressed()
        if keys[pygame.K_PERIOD] or keys[pygame.K_COMMA]:
            replay.paused = True
            if continuous_step_timer >= STEP_DELAY:
                if keys[pygame.K_PERIOD]:
                    replay.step_frames(1)
                if keys[pygame.K_COMMA]:
                    replay.step_frames(-1)
                continuous_step_timer = 0 # Reset timer after a step
        else:
            # If keys aren't held, keep timer primed so the first tap is instant
            continuous_step_timer = STEP_DELAY 

        # ---- 3. Playback update ----
        replay.update(dt_real)

        # ---- Playback update ----
        replay.update(dt_real)
        current_time, skel_global, task_raw, _ = replay.get_frame()
        # task_raw layout expected: [cx, cy, tx, ty, ...]
        cx, cy, cRx, cRy, tx, ty, _, _, _, tn = task_raw.tolist()

        # ---- Skeleton pipeline ----
        # print(f"skelpc {skel_global.shape}")
        skel_pc = convert_global_to_pelvis_centric(skel_global)
        skel_pc_reshaped = skel_pc.reshape(1, -1)
        # print(f"skel_pc_reshaped: {skel_pc_reshaped.shape}")

        # Calibration: average first N frames after reset
        if is_calibrating:
            calibration_buffer.append(skel_pc_reshaped)
            if len(calibration_buffer) >= calibration_frames_needed:
                stack = np.vstack(calibration_buffer)
                neutral_bias = average_quaternions_and_positions(stack)
                is_calibrating = False
                print("✅ Calibration Complete at frame", replay.idx)

            # draw a simple calibration screen
            screen.fill(GREY)
            msg = font.render(
                f"Calibrating... ({len(calibration_buffer)}/{calibration_frames_needed})  "
                f"Frame {replay.idx}/{len(replay.data)-1}",
                True,
                BLACK,
            )
            screen.blit(msg, (20, 20))
            pygame.display.flip()
            continue

        # Optional bias removal (uncomment if you want it). CHANGETARE
        # centered_skele_full = remove_bias(skel_pc_reshaped, neutral_bias)
        # filtered_skele = centered_skele_full[:, mask]
        # print(skel_pc_reshaped.shape)
        filtered_skele = skel_pc_reshaped[:, mask]
        # print(filtered_skele.shape)

        if varianceThreshold:
            clean_skele = filtered_skele[:, feature_mask]
        else:
            clean_skele = filtered_skele

        if WINDOWING:
            history_buffer.append(clean_skele)
            if len(history_buffer) < WINDOW_SIZE:
                continue
            input_vector = np.array(history_buffer).reshape(1, -1)
        else:
            input_vector = clean_skele

        # ---- Predict ----
        cbp_x = float(cx)
        cbp_y = float(cy)
        cbp_x2 = float(cx)
        cbp_y2 = float(cy)

        try:
            normalised_skele = scaler_x.transform(input_vector)
            raw_prediction = model.predict(normalised_skele)
            pixel_prediction = scaler_y.inverse_transform(raw_prediction)

            zx, zy = float(pixel_prediction[0, 0]), float(pixel_prediction[0, 1])
            x_s, y_s, vx_s, vy_s = kf.step(zx, zy)

            kf.x[2, 0] *= VEL_DAMP
            kf.x[3, 0] *= VEL_DAMP

            cbp_x = zx * smoothing_alpha + prev_x * (1 - smoothing_alpha)
            cbp_y = zy * smoothing_alpha + prev_y * (1 - smoothing_alpha)

            print(cbp_x, cbp_y)

            cbp_x2 = zx * smoothing_alpha2 + prev_x2 * (1 - smoothing_alpha2)
            cbp_y2 = zy * smoothing_alpha2 + prev_y2 * (1 - smoothing_alpha2)

            prev_x, prev_y = cbp_x, cbp_y
            prev_x2, prev_y2 = cbp_x2, cbp_y2

        except ValueError as e:
            print(f"Shape Error (mask/scaler mismatch?): {e}")

        # ---- Draw ----
        screen.fill(GREY)
        pygame.draw.circle(screen, WHITE, CENTRE, BIG_R)

        if MONITOR:
            tx *= SCALE_FACTOR
            ty *= SCALE_FACTOR
            cx *= SCALE_FACTOR
            cy *= SCALE_FACTOR
            cbp_x *= SCALE_FACTOR
            cbp_y *= SCALE_FACTOR
            cbp_x2 *= SCALE_FACTOR
            cbp_y2 *= SCALE_FACTOR

        # Target
        try:
            pygame.draw.circle(screen, MAGENTA, (int(tx), int(ty)), TARGET_RADIUS_DRAW)
        except:
            pass

        # Ground truth / recorded cursor (black)
        pygame.draw.circle(screen, BLACK, (int(cx), int(cy)), CONTROL_RADIUS)

        # Prediction (blue-ish) and alt smoothing (red)
        pygame.draw.circle(screen, (0, 0, 250), (int(cbp_x), int(cbp_y)), CONTROL_RADIUS)
        # pygame.draw.circle(screen, (250, 0, 0), (int(cbp_x2), int(cbp_y2)), CONTROL_RADIUS)

        # HUD
        hud1 = font.render(
            f"{'PAUSED' if replay.paused else 'PLAY'}  x{replay.speed:.2f}   "
            f"Frame {replay.idx}/{len(replay.data)-1}   trial={tn}",
            True, BLACK
        )
        screen.blit(hud1, (20, 20))

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()


