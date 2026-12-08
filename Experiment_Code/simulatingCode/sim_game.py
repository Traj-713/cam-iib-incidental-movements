# set it up so this runs live stream whenever run is clicked and closes it whenever game ends

import pygame
import sys
import numpy as np
from multiprocessing import shared_memory
import joblib
from Kalman_filter import Kalman2DConstantVelocity

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code_2/')
from game_experiment.filter_skelbuf import convert_global_to_pelvis_centric, average_quaternions_and_positions, remove_bias

# ---------- Setup ----------
pygame.init()
kf = Kalman2DConstantVelocity(dt=1/120, process_var=200000, meas_var=1-0)
VEL_DAMP = 0.15  # 0.2–0.7 (lower => less overshoot)

display_info = pygame.display.Info()

monitor_index = 1

displays = pygame.display.get_desktop_sizes()

if len(displays) > 1:
    WIDTH, HEIGHT = displays[monitor_index]
else:
    WIDTH, HEIGHT = displays[0]

SCREEN_HEIGHT = 0.51816 # in m      # of SAMSUNG monitor taken from website specifications
SCREEN_PIXEL_HEIGHT = HEIGHT

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Circle Aim Trainer - Timer & Score")
clock = pygame.time.Clock()

# ---------- Colors ----------

GREY = (200, 200, 200)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

MAGENTA = (170, 68, 153)
GREEN = (17, 119, 51)
GREEN = (68, 170, 153)
YELLOW = (221, 204, 119)

# ---------- Big Circle (background) ----------
BIG_R = (HEIGHT-100) // 2
CENTRE = np.array((WIDTH // 2, HEIGHT // 2 - 40))

# Cursor parameters
CURSOR_RADIUS = 20

# Target parameters
TARGET_RADIUS = 50
MAX_RADIUS = 40                        # old radius 50
MIN_RADIUS = CURSOR_RADIUS+3          # +3 for joystick, +5 for arm
POP_DELAY_MS = 300  # ← set your hold time here (milliseconds)   used to be 500
contact_start = {}  # maps id(target) -> first tick when overlap began


TARGET_SPEED = 500      # for js = 500, for person, 800


# Control config
KEYBOARD_SPEED = 300.0     # px/s
JOYSTICK_SPEED = 700.0     # px/s
JOYSTICK_DEADZONE = 0.15


# Game timer & scoring
TIMER = False

smoothing_alpha = 0.2
smoothing_alpha2 = 0.95
prev_x = 0
prev_y = 0
prev_x2, prev_y2 = 0 ,0

# -------- TRAIL VARIABLES ----------
TRIALS = True
# TRIAL_DURATION = 30         # seconds for the round
NUM_TRIALS = 20
NUM_ROUNDS = 10   # rounds per trial

# Trial settings
TRIAL_INTRO_TIME = 2.0          # seconds before countdown appears
TRIAL_COUNTDOWN_TIME = 3.0      # seconds cursor must stay in circle
TRIAL_CIRCLE_RADIUS = 100       # radius of the light-blue countdown circle (px)
TRIAL_DARKEN_ALPHA = 180        # darkness of screen overlay (0–255)
TRIAL_CIRCLE_COLOR = (173, 216, 230, 180)      # semi-transparent light blue RGBA  (cursor *not* centred)
TRIAL_CIRCLE_COLOR_IN = (255, 200, 120, 200)   # ADDED: semi-transparent light orange when cursor is in centre

trial_elapsed = 0.0             # time since start of trial phase
trial_hold_remaining = TRIAL_COUNTDOWN_TIME
trial_phase_done = False        # when True, main game runs as normal
trial_num = 0


# ------- MAIN GAME PARAMETERS ----------
control_methods = ["mouse" , "keyboard" , "joystick" , "right hand", "simulate"]
CONTROL_MODE = control_methods[4]    
SAVE = True
var_target_size = False
moving_target = False


score = 0

sample_task = ((0,0), (0,0), 0, 0, 0)  # cursor pos, target pos, target rad, target speed, time_to_pop


MONITOR = True

SCALE_FACTOR = 0.8

varianceThreshold = True


from collections import deque

# MUST match the Window Size you used in training!
WINDOW_SIZE = 3 
history_buffer = deque(maxlen=WINDOW_SIZE)
WINDOWING = False


if CONTROL_MODE == "simulate":
    try:
        shm_skel = shared_memory.SharedMemory(name="Skeleton_SHM")
        skel_buf = np.ndarray((19 * 7,),
                          dtype=np.float64,
                          buffer=shm_skel.buf)
        shm_task = shared_memory.SharedMemory(name="Task_SHM")
        task_buf = np.ndarray((5,), dtype=np.float64, buffer=shm_task.buf)
        shm_time = shared_memory.SharedMemory(name="Time_SHM")
        time_buf = np.ndarray((1,), dtype=np.float64, buffer=shm_time.buf)
    except:
        print("Simulator is not running")


# linear model

model = joblib.load("decoders_testing/models/linear_model.pkl")
scaler_x = joblib.load("decoders_testing/models/scaler_x.pkl")
scaler_y = joblib.load("decoders_testing/models/scaler_y.pkl")
mask = joblib.load("decoders_testing/models/mask.pkl")
feature_mask = np.load("decoders_testing/models/feature_mask.npy")

# ---------- Game State ----------
font = pygame.font.SysFont(None, 22)
big_font = pygame.font.SysFont(None, 48)

calibration_buffer = []
neutral_bias = np.zeros(126) # Placeholder size, updates automatically
last_time = None
is_calibrating = True 
calibration_frames_needed = 20
gap_thresh = 0.5  # Matches your training script logic

print("Waiting for stream...")


task_data = {}
frame_idx = 0
# ---------- Main Loop ----------
running = True
while running:
    dt = clock.tick(120) / 1000.0

    # Handle quit
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False


    skel_global = skel_buf.copy()                   # from SHM
    current_time = float(time_buf[0])
    task_raw = task_buf.copy()
    current_tx, current_ty = task_raw[2], task_raw[3]

    if last_time is not None:
        dt_sim = current_time - last_time
        
        if dt_sim < 0 or dt_sim > gap_thresh:
            print(f"✨ New Trial Detected! (Time jump: {last_time:.2f} -> {current_time:.2f})")
            print("   -> Resetting Bias & Recalibrating...")
            
            # Reset Calibration State
            is_calibrating = True
            calibration_buffer = []
            neutral_bias = None 
            # ADD THIS: Clear history for the fresh trial
            history_buffer.clear()
            
    last_time = current_time
    # print(skel_global[0:8])
    # print(skel_global.shape)


    skel_pc = convert_global_to_pelvis_centric(skel_global)
    
    skel_pc_reshaped = skel_pc.reshape(1, -1) # Shape (1, 133)

    # 2. CALIBRATION (Using Full Skeleton)
    if is_calibrating:
        calibration_buffer.append(skel_pc_reshaped) # Store full frames
        
        if len(calibration_buffer) >= calibration_frames_needed:
            # Calculate bias on the FULL skeleton
            stack = np.vstack(calibration_buffer)
            neutral_bias = average_quaternions_and_positions(stack)
            is_calibrating = False
            print("✅ Calibration Complete.")
        
        # Draw calibration screen...
        continue

    # 3. REMOVE BIAS (On Full Skeleton)
    # This works because index 0 is still Pelvis, index 7 is Abdomen, etc.
    # centered_skele_full = remove_bias(skel_pc_reshaped, neutral_bias) # CHANGETARE

    # 4. MASKING (Now we can safely drop columns)
    # Shape becomes (1, N_features)
    # filtered_skele = centered_skele_full[:, mask] # CHANGETARE
    filtered_skele = skel_pc_reshaped[:, mask]

    if varianceThreshold:
        clean_skele = filtered_skele[:, feature_mask]
    else:
        clean_skele = filtered_skele

    # 5. WINDOWING & SCALING
    if WINDOWING:
        history_buffer.append(filtered_skele)
        if len(history_buffer) < WINDOW_SIZE:
            continue
        input_vector = np.array(history_buffer).flatten().reshape(1, -1)
    else:
        input_vector = clean_skele

    # 6. PREDICT
    try:
        normalised_skele = scaler_x.transform(input_vector)
        raw_prediction = model.predict(normalised_skele)
        
        pixel_prediction = scaler_y.inverse_transform(raw_prediction)

        zx, zy = float(pixel_prediction[0,0]), float(pixel_prediction[0,1])
        x_s, y_s, vx_s, vy_s = kf.step(zx, zy)
        # control_ball.update(dt, decoded_position=(int(x_s), int(y_s)))

        # cbp_x = int(pixel_prediction[0, 0])
        # cbp_y = int(pixel_prediction[0, 1])
        
        kf.x[2, 0] *= VEL_DAMP
        kf.x[3, 0] *= VEL_DAMP

        cbp_x = (int(pixel_prediction[0, 0]) * smoothing_alpha) + (prev_x * (1 - smoothing_alpha))
        cbp_y = (int(pixel_prediction[0, 1]) * smoothing_alpha) + (prev_y * (1 - smoothing_alpha))

        cbp_x2 = (int(pixel_prediction[0, 0]) * smoothing_alpha2) + (prev_x * (1 - smoothing_alpha2))
        cbp_y2 = (int(pixel_prediction[0, 1]) * smoothing_alpha2) + (prev_y * (1 - smoothing_alpha2))

        prev_x, prev_y = cbp_x, cbp_y
        prev_x2, prev_y2 = cbp_x2, cbp_y2

        # cbp_x = x_s
        # cbp_y = y_s

        # print(f"RAW+PRED: {raw_prediction}")
        # print(cbp_x, cbp_y)
    except ValueError as e:
        print(f"Shape Error: Check your Mask vs Scaler dimensions! {e}")
        # print(f"RAW+PRED: {raw_prediction}")
        # print(cbp_x, cbp_y)



    print(task_buf.copy)
    cx, cy, tx, ty, _ = task_buf.copy()

    # print(f"FRAME {frame_idx}")
    # # print(filtered_skele.shape)

    # print("Global Pelvis:", skel_global[0:7])
    # print("Global Ab:    ", skel_global[7:14])

    # print("PC Pelvis:    ", skel_pc[0:7])
    # print("PC Ab:        ", skel_pc[7:14])


    # print("PC Pelvis:    ", skel_pc[0:7])
    # # print("-" * 60)
    # print(f"Cursor pos: {cx}, {cy}")
    # print("Predicted cursor pos: ", pixel_prediction)
    # print("-" * 60)
    frame_idx += 1

    # Fixed radii for replay
    CONTROL_RADIUS = 20
    TARGET_RADIUS = 50
    TARGET_COLOUR = (170, 68, 153)

    # ------------------------------------------------------------------
    # DRAW
    # ------------------------------------------------------------------
    screen.fill(GREY)
    pygame.draw.circle(screen, WHITE, CENTRE, BIG_R)

    if MONITOR:
        tx *= SCALE_FACTOR
        ty *= SCALE_FACTOR

        cx *= SCALE_FACTOR
        cy *= SCALE_FACTOR

        cbp_x *= SCALE_FACTOR
        cbp_y *= SCALE_FACTOR

    # Draw TARGET (purple/magenta)
    try:
        pygame.draw.circle(
            screen,
            MAGENTA,
            (int(tx), int(ty)),
            TARGET_RADIUS
        )
    except:
        pass
    BALL_COLOR = (0, 0, 0)
    # Draw CONTROL BALL (blue)
    pygame.draw.circle(
        screen,
        BALL_COLOR,
        (int(cx), int(cy)),
        CONTROL_RADIUS
    )

    PRED_BALL_COLOR = (0, 0, 250)
    # Draw CONTROL BALL (blue)
    
    pygame.draw.circle(
        screen,
        PRED_BALL_COLOR,
        (int(cbp_x), int(cbp_y)),
        CONTROL_RADIUS
    )

    # pygame.draw.circle(
    #     screen,
    #     (250,0,0),
    #     (int(cbp_x2), int(cbp_y2)),
    #     CONTROL_RADIUS
    # )


    pygame.display.flip()


pygame.quit()

sys.exit()
