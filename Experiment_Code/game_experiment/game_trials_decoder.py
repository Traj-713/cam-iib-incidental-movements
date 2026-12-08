"""
Notes:

Experiment sequence: 0 = baseline, 1 = expermiment
7 dimension coordinate: [qx,qy,qz,qw, px,py,pz]


"""

import pygame
import sys
import random
import math
import numpy as np
from collections import deque
from multiprocessing import shared_memory
from logging_buffer import log_frame, init_buffer, save_npy
from datetime import timezone, datetime
from train_decoder import start_train_decoder, save_decoder_package, train_refit_decoder
from filter_skelbuf import convert_global_to_pelvis_centric, average_quaternions_and_positions, remove_bias
from load_model import load_decoder_package
from pathlib import Path

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code_2/')

from streamingDataWorkflows.config_streaming import rigidBodyParts, bodyParts

from control.right_hand_controller import RH_projection_onto_screen


# ---------- Setup ----------
pygame.init()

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




# load sounds
pygame.mixer.get_init()

dis_path = "gameSounds/dis2.wav"   # <-- change if needed
pop_path = "gameSounds/pop.wav"


try:
    pop = pygame.mixer.Sound(pop_path)
    dis = pygame.mixer.Sound(dis_path)

    pop.set_volume(1.0)
    dis.set_volume(1.0)

except Exception as e:
    print("ERROR:", repr(e))


# ---------- Colors ----------

GREY = (200, 200, 200)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

MAGENTA = (136, 34, 85)
MAGENTA = (170, 68, 153)
GREEN = (17, 119, 51)
GREEN = (68, 170, 153)
YELLOW = (221, 204, 119)

# ---------- Big Circle (background) ----------
BIG_R = (HEIGHT-100) // 2
CENTRE = np.array((WIDTH // 2, HEIGHT // 2 - 40))

# print(BIG_R, CENTRE, HEIGHT, WIDTH)        # 550 [960 560] 1200 1920

# Cursor parameters
CURSOR_RADIUS = 20

# Target parameters


TARGET_RADIUS = 60
MAX_RADIUS = 60                        # old radius 50
MIN_RADIUS = CURSOR_RADIUS+20          # +3 for joystick, +5 for arm
POP_DELAY_MS = 300  # ← set your hold time here (milliseconds)   used to be 500
contact_start = {}  # maps id(target) -> first tick when overlap began
spawn_delay_amount = 0.5
spawn_delay = 0
TARGET_LIFETIME = 5

TARGET_SPEED = 400      # for js = 500, for person, 800


# Control config
KEYBOARD_SPEED = 300.0     # px/s
JOYSTICK_SPEED = 700.0     # px/s
JOYSTICK_DEADZONE = 0.15


# Game timer & scoring
TIMER = False


# --------- TRIAL VARIABLES ---------
TRIALS = True
TRIAL_INTRO_TIME = 8.0          # seconds before countdown appears
TRIAL_COUNTDOWN_TIME = 1.5      # seconds cursor must stay in circle
TRIAL_CIRCLE_RADIUS = 50       # radius of the light-blue countdown circle (px)
TRIAL_DARKEN_ALPHA = 180        # darkness of screen overlay (0–255)
TRIAL_CIRCLE_COLOR = (173, 216, 230, 180)      # semi-transparent light blue RGBA  (cursor *not* centred)
TRIAL_CIRCLE_COLOR_IN = (255, 200, 120, 200)   # ADDED: semi-transparent light orange when cursor is in centre


trial_elapsed = 0.0             # time since start of trial phase
trial_hold_remaining = TRIAL_COUNTDOWN_TIME
trial_phase_done = False        # when True, main game runs as normal
trial_num = 0


# -------- MODEL VARIABLES ---------

TRAINING_TRIALS = 5
# CALIBRATION_TRIALS = 2
DECODER_TRAINED = False
reFit_DECODER_TRAINED = False
NUM_ROUNDS = 10   # rounds per trial




prefix = [0] * TRAINING_TRIALS
trial_sequence = [1,0,1,0,1,0,1,0,1,0,1]    # this final trial may use a decoder that has retrained on all previous data

# 3. Combine them (Prefix + Shuffled List)
# trial_sequence = [1] * len(trial_sequence)               #COMMENT THIS OUT
experiment_sequence = prefix + trial_sequence

# experiment_sequence = [0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]

NUM_TRIALS = len(experiment_sequence)

print(f"Sequence generated, Total trials: {len(experiment_sequence)}")
print(experiment_sequence)



# --- Decoder Calibration Globals ---
CALIBRATION_WINDOW = 0.2     # Seconds (The 't' variable)             
temp_calibration_buffer = []   # Stores (skeleton, screen, task) tuples temporarily
decoder_offset = None
decoder_gain = 1.0   

# --- SMOOTHING SETUP ---
# Alpha controls the balance between "Snap" and "Smoothness"
# 0.1 = Very Smooth (High Lag)
# 0.9 = Very Snappy (High Jitter)
# Start with 0.2 or 0.3 for a mouse-like feel.

smoothing_alpha = 0.7




# MUST match the Window Size you used in training!  3 in training
WINDOW_SIZE = None
if WINDOW_SIZE:
    history_buffer = deque(maxlen=WINDOW_SIZE)




# Initialize previous position (center of screen)
prev_x, prev_y = WIDTH // 2, HEIGHT // 2

model, scaler_x, scaler_y, bodyPart_mask = None, None, None, None
dec_model, dec_scaler_x, dec_scaler_y, dec_bodyPart_mask = None, None, None, None
reFit_model, reFit_scaler_x, reFit_scaler_y, reFit_bodyPart_mask = None, None, None, None

varThresh = True
if varThresh:
    feature_mask, dec_feature_mask, reFit_feature_mask = None, None, None


# -------- MAIN GAME VARIABLES -------------
control_methods = ["mouse" , "keyboard" , "joystick" , "right hand", "decoder"]

# ------------------- CHANGE THESE VARIABLES ---------------
CONTROL_MODE = control_methods[3]

SAVE = True
save_folder = "P17"
rightHand = True            # True participant is right handed, False participant is left handed

# ----------------------------------------------------------

forearmInt = 26


var_target_size = False
moving_target = True

score = 0
round_counter = 0



sample_task = ((np.nan,np.nan), (np.nan,np.nan), (np.nan, np.nan), np.nan, np.nan, np.nan, trial_num, 0)  # cursor pos, raw_cursor_pos, target pos, target rad, target speed, time_to_pop, trial num, control method for trial

sharedMemoryName = "Motiv Dump"
sharedMemSize = 52*7

try:                                                # 52 rigid bodies, 7 coordinates, 8 bits 
    shared_block = shared_memory.SharedMemory(size=52 * 7 * 8, name=sharedMemoryName, create=False)
    shared_array = np.ndarray(shape=(52,7), dtype=np.float64, buffer=shared_block.buf)
    print("accessed motiv data")

except:
    print("Could not access Motiv data")
    shared_array = None

# get correct forearm

if rightHand:
    forearmInt = 26
else:
    forearmInt = 7



def get_motiv_info():
    try: 
        return shared_array[0:-1].copy(), shared_array[forearmInt].copy(), shared_array[-1].copy()   # skeleton, control limb, screen

    except:
        print("Failed to get Motiv data")
        return None


# ---------- Helpers ----------
def rand_point_in_circle(center, radius):
    theta = random.uniform(0, 2 * math.pi)
    r = radius * math.sqrt(random.random())
    return (center[0] + r * math.cos(theta), center[1] + r * math.sin(theta))

def dist2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy

def project_point_to_circle_boundary(center, radius, point):
    vx = point[0] - center[0]
    vy = point[1] - center[1]
    d2 = vx * vx + vy * vy
    if d2 == 0 or d2 <= radius * radius:
        return (point[0], point[1])
    d = math.sqrt(d2)
    ux, uy = vx / d, vy / d
    px = center[0] + ux * radius
    py = center[1] + uy * radius
    return (px, py)

def non_overlapping_spawn(existing_targets, ball_pos, ball_r, target_r, max_tries=1000):
    """
    Sample a point inside BIG_R - target_r that does not overlap:
      - the control ball (>= ball_r + target_r)
      - any existing target (>= 2 * target_r)
    """
    safe_R = BIG_R - target_r
    min_ball_sep2 = (ball_r + target_r) ** 2.5
    min_target_sep2 = (2 * target_r) ** 2

    for _ in range(max_tries):
        x, y = rand_point_in_circle(CENTRE, safe_R)
        p = (x, y)

        # Check vs ball
        if dist2(p, ball_pos) <= min_ball_sep2:
            continue

        # Check vs existing targets
        ok = True
        for t in existing_targets:
            if dist2(p, t.pos) <= min_target_sep2:
                ok = False
                break
        if ok:
            return (int(x), int(y))

    # Fallback: place opposite to ball, near boundary, then nudge until non-overlapping if possible
    vx = ball_pos[0] - CENTRE[0]
    vy = ball_pos[1] - CENTRE[1]
    if vx == 0 and vy == 0:
        angle = random.uniform(0, 2 * math.pi)
        x = CENTRE[0] + math.cos(angle) * (0.9 * safe_R)
        y = CENTRE[1] + math.sin(angle) * (0.9 * safe_R)
    else:
        d = math.hypot(vx, vy)
        ux, uy = vx / d, vy / d
        x = CENTRE[0] - ux * (0.9 * safe_R)
        y = CENTRE[1] - uy * (0.9 * safe_R)

    return (int(x), int(y))

# ---------- Classes ----------


class StratifiedTargetSpawner:
    def __init__(self, center, radius, unique_positions, repetitions):
        """
        center: (x, y) tuple
        radius: The specific distance from center to spawn targets (The "Edge")
        unique_positions: Number of distinct angles around the ring
        repetitions: How many times to visit each angle
        """
        self.center = center
        self.radius = radius
        self.queue = []
        
        # Generate the full queue immediately
        self._generate_edge_sequence(unique_positions, repetitions)

    def _generate_edge_sequence(self, n_unique, n_repeats):
        print(f"DEBUG: Generating Edge Ring with {n_unique} slots x {n_repeats} repeats...")
        
        base_grid = []
        
        # 1. Calculate Evenly Spaced Angles
        #    We slice the circle into 'n_unique' perfect pieces
        angles = np.linspace(0, 2 * math.pi, n_unique*n_repeats, endpoint=False)
        # print(angles)
        
        for theta in angles:
            # We strictly use self.radius (the edge)
            # Optional: Add tiny angular jitter (+/- 2 deg) to prevent "gaming" the system
            # jitter = np.random.uniform(-0.03, 0.03) 
            # final_theta = theta + jitter
            final_theta = theta 
            
            x = self.center[0] + self.radius * math.cos(final_theta)
            y = self.center[1] + self.radius * math.sin(final_theta)
            
            base_grid.append((int(x), int(y)))
        
        # 2. Multiply by Repetitions and Shuffle
        #    This ensures every angle is visited exactly 'n_repeats' times
        full_deck = base_grid
        random.shuffle(full_deck)
        
        self.queue = full_deck

    def get_next_pos(self, player_pos, player_radius, target_radius, min_travel_dist=200):
        """
        Pops the next target. 
        Enforces both:
        1. No Overlap (Physical safety)
        2. Minimum Travel Distance (Gameplay challenge)
        """
        attempts = 0
        max_attempts = len(self.queue)
        
        # Determine the absolute minimum squared distance required
        # Must be at least enough to not overlap, but ideally 'min_travel_dist'
        safety_gap = (player_radius + target_radius + 10)
        required_dist = max(safety_gap, min_travel_dist)
        required_dist_sq = required_dist ** 2
        
        while attempts < max_attempts:
            if not self.queue:
                print("WARNING: Target queue exhausted! Refilling...")
                self._generate_edge_sequence(10, 1)
            
            # 1. Peek at top card
            candidate = self.queue.pop(0)
            cx, cy = candidate
            
            # 2. Calculate Distance from Current Cursor
            dist_sq = (cx - player_pos[0])**2 + (cy - player_pos[1])**2
            
            # 3. Check Condition
            if dist_sq >= required_dist_sq:
                return candidate
            else:
                # Too close! Put it at the bottom of the deck and try next
                self.queue.append(candidate)
                attempts += 1
                
        # If IMPOSSIBLE to find a target far enough (e.g. deck only has 1 item left),
        # return the candidate anyway to avoid crash.
        return candidate

class Target:
    def __init__(self, pos, radius, move=False, speed=0, time_alive=0):
        self.radius = radius
        self.pos = [float(pos[0]), float(pos[1])]   # use list for easy mutation
        self.angle = random.uniform(0, 2 * math.pi)
        self.colour = MAGENTA
        self.move = move
        self.speed = speed
        self.time_alive = time_alive
        self.contact = False
        self.alive = True

        # Give each target a random velocity if it moves
        if self.move:
            self.vel = [speed * math.cos(self.angle), self.speed * math.sin(self.angle)]
        else:
            self.vel = [0, 0]

    def update(self, arena_center, arena_radius, dt=0):
        """Move target if self.move is True and bounce off arena edge."""
        if not self.move:
            return

        # update position
        self.pos[0] += self.vel[0] * dt
        self.pos[1] += self.vel[1] * dt

        # check distance from arena center
        dx = self.pos[0] - arena_center[0]
        dy = self.pos[1] - arena_center[1]
        dist = math.sqrt(dx**2 + dy**2)

        # bounce off circular arena boundary
        if dist + self.radius > arena_radius:
            # reflect velocity vector
            nx, ny = dx / dist, dy / dist
            dot = self.vel[0] * nx + self.vel[1] * ny
            self.vel[0] -= 2 * dot * nx
            self.vel[1] -= 2 * dot * ny

            self.angle = math.atan2(self.vel[1], self.vel[0])
            # move slightly inside boundary
            overlap = dist + self.radius - arena_radius
            self.pos[0] -= nx * overlap
            self.pos[1] -= ny * overlap

    def draw(self, surface):
        pygame.draw.circle(surface, self.colour, (int(self.pos[0]), int(self.pos[1])), self.radius)


class Player:
    """
    Drives a yellow ball using one of three input modes:
      - "mouse": follows the cursor
      - "keyboard": arrow/WASD at KEYBOARD_SPEED
      - "joystick": left stick at JOYSTICK_SPEED
    Ball is clamped inside the big circle.
    """
    def __init__(self, mode="mouse", radius=CURSOR_RADIUS, colour=BLACK, shared_memory_name= None):
        self.mode = mode
        self.radius = radius
        self.colour = colour
        self.shared_memory_name = shared_memory_name

        self._x = float(CENTRE[0])
        self._y = float(CENTRE[1])
        self.raw_x = float(CENTRE[0])
        self.raw_y = float(CENTRE[1])
        self.joy = None
        self._init_joystick()


    def _init_joystick(self):       # will make this once i know what the joystick outputs
        pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            self.joy = pygame.joystick.Joystick(0)
            self.joy.init()
        else:
            self.joy = None

    def set_mode(self, mode):
        self.mode = mode
        if self.mode == "joystick" and self.joy is None:
            self._init_joystick()


    @property
    def pos(self):
        return (int(self._x), int(self._y))
    
    @property
    def raw_pos(self):
        return (int(self.raw_x), int(self.raw_y))

    def _clamp_inside(self):
        px, py = project_point_to_circle_boundary(CENTRE, BIG_R - self.radius, (self._x, self._y))
        self._x, self._y = px, py

    def update(self, dt, right_hand_projection=(0,0), decoded_position=(0,0)):
        if self.mode == "mouse":
            mx, my = pygame.mouse.get_pos()
            self._x, self._y = mx, my
            self.raw_x, self.raw_y = self._x, self._y
            self._clamp_inside()

        elif self.mode == "keyboard":
            keys = pygame.key.get_pressed()
            vx = vy = 0.0
            if keys[pygame.K_LEFT] or keys[pygame.K_a]: vx -= 1.0
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]: vx += 1.0
            if keys[pygame.K_UP] or keys[pygame.K_w]: vy -= 1.0
            if keys[pygame.K_DOWN] or keys[pygame.K_s]: vy += 1.0
            mag = math.hypot(vx, vy)
            if mag > 0:
                vx /= mag
                vy /= mag
            self._x += vx * KEYBOARD_SPEED * dt
            self._y += vy * KEYBOARD_SPEED * dt
            self._clamp_inside()

        elif self.mode == "joystick":
            if self.joy is None:
                self._init_joystick()
            ax_x = ax_y = 0.0
            if self.joy is not None and self.joy.get_init():
                ax_x = self.joy.get_axis(0)
                ax_y = self.joy.get_axis(1)
                if abs(ax_x) < JOYSTICK_DEADZONE: ax_x = 0.0
                if abs(ax_y) < JOYSTICK_DEADZONE: ax_y = 0.0
            self._x += ax_x * JOYSTICK_SPEED * dt
            self._y += ax_y * JOYSTICK_SPEED * dt
            self._clamp_inside()

        elif self.mode == "right hand":
            self._x, self._y = right_hand_projection[0], right_hand_projection[1]
            self.raw_x, self.raw_y = self._x, self._y
            self._clamp_inside()

        elif self.mode == "decoder":
            self._x, self._y = decoded_position[0], decoded_position[1]
            self.raw_x, self.raw_y = self._x, self._y
            self._clamp_inside()
    

    def draw(self, surface):
        pygame.draw.circle(surface, self.colour, self.pos, self.radius)



def spawn_target(control_ball, target_radius=TARGET_RADIUS, existing=None):
    global score
    if existing is None:
        existing = []
    if var_target_size:
        target_radius = np.random.uniform(MIN_RADIUS, MAX_RADIUS)

    # if trial_num <= CALIBRATION_TRIALS-100:
    #     try:
    #         min_travel = BIG_R
    #         p = target_spawner.get_next_pos(
    #             player_pos=control_ball.pos, 
    #             player_radius=control_ball.radius, 
    #             target_radius=target_radius,
    #             min_travel_dist=min_travel   # <--- ADDED HERE
    #         )
    #         # print(p)
    #     except:
    #         p = non_overlapping_spawn(existing, control_ball.pos, control_ball.radius, target_radius)
    # else:
    p = non_overlapping_spawn(existing, control_ball.pos, control_ball.radius, target_radius)

    if moving_target:
        # speed = np.random.uniform(200, TARGET_SPEED)
        u = np.random.rand()          # uniform in [0,1]
        bias = 0.4                    # <1 biases toward high values
        speed = 200 + (TARGET_SPEED - 200) * (u ** bias)
        return [Target(p, target_radius, move=True, speed=speed)]


    return [Target(p, target_radius)]




# ---------- Game State ----------
font = pygame.font.SysFont(None, 22)
big_font = pygame.font.SysFont(None, 48)

# target_spawner = StratifiedTargetSpawner(
#     center=CENTRE, 
#     radius=BIG_R - 50,     # Adjust as needed (max reach distance)
#     unique_positions=NUM_ROUNDS,  # e.g. CALIBRATION_TRIALS
#     repetitions=CALIBRATION_TRIALS         # e.g. NUM_ROUNDS
# )

def start_new_round():
    global remaining_time, score, targets, control_ball, round_active, time_duration, spawn_delay
    # remaining_time = float(TRIAL_DURATION)
    time_duration = 0
    score = 0
    round_active = True
    control_ball = Player(mode=CONTROL_MODE)
    targets = []
    spawn_delay = spawn_delay_amount
    targets = spawn_target(control_ball)


start_new_round()


# Optional: hide system cursor in mouse mode only
# pygame.mouse.set_visible(False if CONTROL_MODE == "mouse" else True)


# Creates numpy
logging_buffer = init_buffer(rigidBodyParts, bodyParts, tz=timezone.utc, include_screen=True, sample_taskData=sample_task)
primary_mask = logging_buffer["mask"]

task_data = {}

last_timer_value = 0

print("Trial 1. Baseline")


# ---------- Main Loop ----------
running = True
while running:
    dt = clock.tick(120) / 1000.0  # seconds
    time_duration += dt
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    

    # CONTROL MODES

    if control_ball.mode == "right hand":

        skeleton_data_update, right_hand_state, screen_state = get_motiv_info()

        right_hand_projection = RH_projection_onto_screen(right_hand_state, screen_state)

        if rightHand:
            cursor_pos = CENTRE + np.array([right_hand_projection[0], -right_hand_projection[1]])  * (SCREEN_PIXEL_HEIGHT / SCREEN_HEIGHT) # tweak
        else:
            cursor_pos = np.array([right_hand_projection[0], -right_hand_projection[1]])  * (SCREEN_PIXEL_HEIGHT / SCREEN_HEIGHT) # tweak
        # print(cursor_pos)
        prev_x, prev_y = cursor_pos[0], cursor_pos[1]
        control_ball.update(dt, right_hand_projection=cursor_pos)

    elif control_ball.mode == "joystick":
        skeleton_data_update, right_hand_state, screen_state = get_motiv_info()
        control_ball.update(dt)
    
    elif control_ball.mode == "decoder":

        skeleton_data_update, _,  screen_state = get_motiv_info()

        skeleton_data_primary_filtered = skeleton_data_update.flatten()[primary_mask]       # gets the base skeleton parts (does not include fingers, toes etc)

        pc_skeleton = convert_global_to_pelvis_centric(skeleton_data_primary_filtered)

        skeleton_bodyPart_masked = pc_skeleton[bodyPart_mask].reshape(1,-1)     # masks body parts not used in training or in calculating decoder offset

        # centered_skeleton = remove_bias(skeleton_bodyPart_masked, decoder_offset)

        centered_skeleton = skeleton_bodyPart_masked        # CHANGETARE

        if WINDOW_SIZE:

            # --- NEW: UPDATE HISTORY BUFFER ---
            # Add the current centered frame to our history
            history_buffer.append(centered_skeleton)

            # We can ONLY predict if we have enough history (3 frames)
            if len(history_buffer) < WINDOW_SIZE:
                # Not enough data yet? Just hold the previous position or wait
                control_ball.update(dt, decoded_position=(int(prev_x), int(prev_y)))
                continue
            
            # --- NEW: PREPARE WINDOWED INPUT ---
            # 1. Stack the 3 frames in the buffer: (3, 1, Features)
            # 2. Flatten them to match training shape: (1, Features * 3)
            input_vector = np.array(history_buffer).flatten().reshape(1, -1)

            if varThresh:
                input_vector = input_vector[:, feature_mask]

            # Scale & Predict (Now using the massive windowed vector)
            normalised_skele = scaler_x.transform(input_vector)
            raw_prediction = model.predict(normalised_skele)
            pixel_prediction = scaler_y.inverse_transform(raw_prediction)

            curr_x = int(pixel_prediction[0, 0])
            curr_y = int(pixel_prediction[0, 1])


        else:
            if varThresh:
                centered_skeleton = centered_skeleton[:, feature_mask]
            normalised_skeleton = scaler_x.transform(centered_skeleton)
            raw_prediction = model.predict(normalised_skeleton)
            pixel_prediction = scaler_y.inverse_transform(raw_prediction)

            # 1. Get the "Noisy" Target
            target_x = pixel_prediction[0, 0]
            target_y = pixel_prediction[0, 1]

            # 2. Apply Exponential Smoothing
            # Formula: current = (target * alpha) + (previous * (1 - alpha))
            curr_x = (target_x * smoothing_alpha) + (prev_x * (1 - smoothing_alpha))
            curr_y = (target_y * smoothing_alpha) + (prev_y * (1 - smoothing_alpha))

            # 3. Update the "Previous" value for the next frame
            prev_x, prev_y = curr_x, curr_y

            # 4. Use the smoothed values
        control_ball.update(dt, decoded_position=(int(curr_x), int(curr_y)))

    else:
        control_ball.update(dt)


    # Background + big circle
    screen.fill(GREY)
    pygame.draw.circle(screen, WHITE, CENTRE, BIG_R)

    # TRIAL LOGIC

    if TRIALS and not trial_phase_done:
        # --- Trial gating phase ---
        if trial_num >= NUM_TRIALS:
            running = False
        
        if control_ball.mode != "mouse":
            if trial_num >= TRAINING_TRIALS and not DECODER_TRAINED:
                # train decoder
                if varThresh:
                    model, scaler_x, scaler_y, bodyPart_mask, feature_mask = start_train_decoder(logging_buffer, rightHand, varThresh, WINDOW_SIZE=WINDOW_SIZE)
                    dec_model, dec_scaler_x, dec_scaler_y, dec_bodyPart_mask, dec_feature_mask = model, scaler_x, scaler_y, bodyPart_mask, feature_mask
                    print(dec_bodyPart_mask.shape)
                else:
                    model, scaler_x, scaler_y, bodyPart_mask = start_train_decoder(logging_buffer, rightHand, varThresh, WINDOW_SIZE=WINDOW_SIZE)
                    dec_model, dec_scaler_x, dec_scaler_y, dec_bodyPart_mask = model, scaler_x, scaler_y, bodyPart_mask
                DECODER_TRAINED = True
                print("Transitioned into Decoder Phase")


            # REMOVE BEFORE RESTARTING EXPERIMENTS!!!!!!!**********************************************************************************

            # if trial_num == 7:
            #     smoothing_alpha = 0.8
            #     print(smoothing_alpha)

            # if trial_num == 9:
            #     smoothing_alpha = 0.7
            #     print(smoothing_alpha)

            # if trial_num == 11:
            #     smoothing_alpha = 0.6
            #     print(smoothing_alpha)


            if trial_num == len(experiment_sequence) - 1 and not reFit_DECODER_TRAINED: 
                if varThresh:
                    model, scaler_x, scaler_y, bodyPart_mask, feature_mask = train_refit_decoder(logging_buffer, rightHand, varThresh, WINDOW_SIZE=WINDOW_SIZE)
                    reFit_model, reFit_scaler_x, reFit_scaler_y, reFit_bodyPart_mask, reFit_feature_mask = model, scaler_x, scaler_y, bodyPart_mask, feature_mask
                else:
                    model, scaler_x, scaler_y, bodyPart_mask = train_refit_decoder(logging_buffer, rightHand, varThresh, WINDOW_SIZE=WINDOW_SIZE)
                    reFit_model, reFit_scaler_x, reFit_scaler_y, reFit_bodyPart_mask = model, scaler_x, scaler_y, bodyPart_mask
                reFit_DECODER_TRAINED = True
                print("Transitioned into reFIT Decoder Phase")
                

            # TRAINING PROTOCOL HERE

            # Draw the cursor so we can "ghost" it under the overlay

            control_ball.mode = "right hand"

        # control_ball.
        control_ball.draw(screen)

        # Darken the entire screen
        dark_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        dark_surf.fill((0, 0, 0, TRIAL_DARKEN_ALPHA))
        screen.blit(dark_surf, (0, 0))

        # Update trial timer
        trial_elapsed += dt

        # Only show the countdown circle after the intro time
        if trial_elapsed >= TRIAL_INTRO_TIME:
            circle_center = (int(CENTRE[0]), int(CENTRE[1]))
            circle_radius = TRIAL_CIRCLE_RADIUS

            # Check if cursor is entirely inside the circle
            cpos = control_ball.pos
            dx = cpos[0] - circle_center[0]
            dy = cpos[1] - circle_center[1]
            inside = (dx * dx + dy * dy) <= (circle_radius - control_ball.radius) ** 2


            if inside:
                # 1. Count down
                trial_hold_remaining -= dt 
                if trial_hold_remaining < 0:
                    trial_hold_remaining = 0.0
                

                if trial_hold_remaining <= CALIBRATION_WINDOW:

                    curr_task = (control_ball.pos, control_ball.raw_pos, (np.nan,np.nan), np.nan, np.nan, np.nan, (-trial_num-1), experiment_sequence[trial_num])
                    try:    
                        temp_calibration_buffer.append((skeleton_data_update, screen_state, curr_task))
                    except:
                        temp_calibration_buffer.append((None, None, curr_task))


            else:

                trial_hold_remaining = TRIAL_COUNTDOWN_TIME
                
                temp_calibration_buffer = []

            # Choose circle colour based on whether cursor is centred
            circle_color = TRIAL_CIRCLE_COLOR_IN if inside else TRIAL_CIRCLE_COLOR

            # Semi-transparent circle
            circle_surf = pygame.Surface((2 * circle_radius, 2 * circle_radius), pygame.SRCALPHA)
            pygame.draw.circle(circle_surf, circle_color,
                               (circle_radius, circle_radius), circle_radius)
            screen.blit(circle_surf, (circle_center[0] - circle_radius,
                                      circle_center[1] - circle_radius))

            # Countdown text
            if trial_hold_remaining >= 0.0:
                count_value = math.ceil(trial_hold_remaining*2)
                count_str = str(count_value)

            count_font = big_font  # reuse existing big_font
            count_txt = count_font.render(count_str, True, WHITE)
            count_rect = count_txt.get_rect(center=circle_center)
            screen.blit(count_txt, count_rect)

            # When timer fully counts down while staying inside circle, proceed to main game
            if trial_hold_remaining <= 0.0:            
                # --- COMMIT STEP ---
                if len(temp_calibration_buffer) > 0:
                    # print(f"Calibrating on {len(temp_calibration_buffer)} frames...")
                    
                    # A. Log the data to the main buffer
                    for frame in temp_calibration_buffer:
                        skel, scr, tsk = frame
                        log_frame(logging_buffer, skeletonData=skel, taskData=tsk, screenData=scr)
                    
                    
                    try:
                        # print("\n--- DEBUG: CALIBRATION STEP-BY-STEP ---")
                        
                        # 1. Stack raw data
                        list_of_frames = [x[0].flatten() for x in temp_calibration_buffer]
                        raw_skeletons = np.vstack(list_of_frames)
                        # print(f"1. Stacked Raw Shape:      {raw_skeletons.shape} (Frames x All_Cols)")

                        # 2. Primary Filter (Standard 19 bones)
                        raw_skeletons_primary = raw_skeletons[:, primary_mask]
                        # print(f"2. Primary Filter Shape:   {raw_skeletons_primary.shape} (Frames x 133)")

                        # 3. Transform to Pelvis Centric
                        processed_rows = [convert_global_to_pelvis_centric(row) for row in raw_skeletons_primary]
                        pc_skeletons = np.array(processed_rows)
                        
                        
                        # print(f"3. Pelvis-Centric Shape:   {pc_skeletons.shape} (Should match Step 2)")

                        # 4. Apply Body Part Mask
                        # print(f"   -> bodyPart_mask sum:   {np.sum(bodyPart_mask)} True values")
                        data_body_masked = pc_skeletons[:, bodyPart_mask]
                        # print(f"4. Body Part Mask Shape:   {data_body_masked.shape}")

                        # 5. Apply Feature Mask
                        # if WINDOWING:
                        #     indexes = len(feature_mask) / WINDOW_SIZE
                        #     print(f"   -> feature_mask sum:    {np.sum(feature_mask[:indexes])} True values")
                        #     relevant_data = data_body_masked[:, feature_mask]                           # MIGHT NEED TO CHANGE THIS IF WINDOWING
                        #     print(f"5. Final Features Shape:   {relevant_data.shape}")
                        # else:
                        #     indexes = len(feature_mask) / WINDOW_SIZE
                        #     print(f"   -> feature_mask sum:    {np.sum(feature_mask)} True values")
                        #     relevant_data = data_body_masked[:, feature_mask]                          
                        #     print(f"5. Final Features Shape:   {relevant_data.shape}")

                        # 6. Calculate Mean

                        decoder_offset = average_quaternions_and_positions(data_body_masked)

                        
                        # print(f"6. Final Offset Shape:     {decoder_offset.shape}")
                        # print("---------------------------------------\n")

                        if DECODER_TRAINED:
                            if experiment_sequence[trial_num]:
                                if trial_num == len(experiment_sequence)-1:
                                    print(f"Trial {trial_num+1}. ReFIT Decoder")
                                else:
                                    print(f"Trial {trial_num+1}. Decoder")
                                control_ball.mode = "decoder"
                                CONTROL_MODE = "decoder"
                            else:
                                print(f"Trial {trial_num+1}. Baseline")
                                control_ball.mode = "right hand"
                                CONTROL_MODE = "right hand"
                        
                    except Exception as e:
                        # print(f"Calibration Calculation Failed: {e}")
                        pass

                    # C. Clear temp buffer for next time
                    temp_calibration_buffer = []
                trial_phase_done = True
                trial_hold_remaining = TRIAL_COUNTDOWN_TIME
                spawn_delay = 0
                trial_elapsed = 0.0
                round_counter = 0
                trial_num += 1
                

        # Show the trial overlay frame and skip the rest of the game logic for this frame
        pygame.display.flip()
        continue



    # Handle collisions & scoring (only while active)

    if round_active:
        cpos = control_ball.pos
        cr = control_ball.radius

        now = pygame.time.get_ticks()
        popped_ids = set()

        # Check continuous overlap per target
        for t in targets:
            touching = dist2(cpos, t.pos) <= (t.radius - cr) ** 2
            tid = id(t)

            if touching:
                t.contact = True
                # start or accumulate overlap
                if tid not in contact_start:
                    contact_start[tid] = now
                    t.colour = GREEN
                elif now - contact_start[tid] < POP_DELAY_MS:
                    make_white = int(round(((now-contact_start[tid]) / POP_DELAY_MS) * 100))

                    new_colour = (make_white, GREEN[2]+make_white/2, make_white)
                    new_colour = (GREEN[0]+make_white/2, GREEN[1]+make_white/3, GREEN[2]+make_white/3)
                    t.colour = new_colour


                elif now - contact_start[tid] >= POP_DELAY_MS:     # target popped
                    popped_ids.add(tid)
                    t.alive = False
                
            elif t.time_alive >= TARGET_LIFETIME and t.contact == False:
                popped_ids.add(tid)

            else:
                # broke contact → reset timer
                t.contact = False
                t.colour = MAGENTA
                contact_start.pop(tid, None)
                

        # Remove popped targets and update score
        before = len(targets)
        if popped_ids:
            targets = [t for t in targets if id(t) not in popped_ids]
            # cleanup timers for removed targets
            for tid in popped_ids:
                contact_start.pop(tid, None)
                spawn_delay = spawn_delay_amount

        popped = before - len(targets)
        if popped > 0:
            if t.contact==True:
                score += popped
                pop.play()
            round_counter += popped
        

        if len(targets) == 0:
            spawn_delay -= dt
            if round_counter >= NUM_ROUNDS and TRIALS == True and spawn_delay <= 0.1:
                    trial_phase_done = False
                    printed = False

            elif spawn_delay <= 0:
                targets = spawn_target(control_ball, existing=targets)
                spawn_delay = spawn_delay_amount

    


    # Draw targets and ball
    for t in targets:
        t.update(CENTRE, BIG_R, dt)
        if t.alive:
            t.draw(screen)
            t.time_alive += dt
            last_timer_value = TARGET_LIFETIME - t.time_alive

            if t.time_alive >= TARGET_LIFETIME and t.contact == False:
                #target fade away
                last_timer_value = 0.00
                dis.play()
                t.alive = False
                pass

    control_ball.draw(screen)

    score_text = f"SCORE: {score}"  #NUM_ROUNDS -  # maybe have targets left as well. Make score cumulative but reset targets left in trial
    targets_left_text = f"REMAINING: {NUM_ROUNDS - round_counter}"
    trial_text = f"TRIAL: {int(math.ceil(trial_num))}"
    timer_text = f"{abs(last_timer_value):.2f}"

    # if len(targets) == 0 or targets[0].time_alive >= TARGET_LIFETIME:
    #     timer_text = f"{0:.2f}"
    # else:
    #     timer_text = f"{TARGET_LIFETIME - targets[0].time_alive:.2f}"


    font_size = 64  
    font = pygame.font.SysFont("Verdana", font_size, bold=True)  

    # Render score text
    sc_txt = font.render(score_text, True, WHITE)
    sc_text_rect = sc_txt.get_rect()
    sc_text_rect.topleft = (WIDTH - sc_text_rect.width - 10, HEIGHT - sc_text_rect.height - 64)  

    # Draw black box behind the text (slightly larger than text)
    padding = 10
    sc_background_rect = pygame.Rect(
        sc_text_rect.left - padding,
        sc_text_rect.top - padding,
        sc_text_rect.width + 2 * padding,
        sc_text_rect.height + 2 * padding
    )
    pygame.draw.rect(screen, (0, 0, 0), sc_background_rect, border_radius=8)
    screen.blit(sc_txt, sc_text_rect)

    # Render how many targets left
    tl_txt = font.render(targets_left_text, True, WHITE)
    tl_text_rect = tl_txt.get_rect()
    tl_text_rect.topleft = (10,10)  

    # Draw black box behind the text (slightly larger than text)
    padding = 10
    tl_background_rect = pygame.Rect(
        tl_text_rect.left - padding,
        tl_text_rect.top - padding,
        tl_text_rect.width + 2 * padding,
        tl_text_rect.height + 2 * padding
    )
    pygame.draw.rect(screen, (0, 0, 0), tl_background_rect, border_radius=8)
    screen.blit(tl_txt, tl_text_rect)
    

    # render trial_text
    tr_txt = font.render(trial_text, True, WHITE)
    tr_text_rect = tr_txt.get_rect()
    tr_text_rect.topleft = (WIDTH - 10 - tr_text_rect.width, 10)  

    # Draw black box behind the text (slightly larger than text)
    padding = 10
    tr_background_rect = pygame.Rect(
        tr_text_rect.left - padding,
        tr_text_rect.top - padding,
        tr_text_rect.width + 2 * padding,
        tr_text_rect.height + 2 * padding
    )
    pygame.draw.rect(screen, (0, 0, 0), tr_background_rect, border_radius=8)

    screen.blit(tr_txt, tr_text_rect)


    tm_txt = font.render(timer_text, True, WHITE)
    tm_text_rect = tm_txt.get_rect()
    tm_text_rect.topleft = (10, HEIGHT - 64 - tm_text_rect.height)  

    # Draw black box behind the text (slightly larger than text)
    padding = 10
    tm_background_rect = pygame.Rect(
        tm_text_rect.left - padding,
        tm_text_rect.top - padding,
        tm_text_rect.width + 2 * padding,
        tm_text_rect.height + 2 * padding
    )
    pygame.draw.rect(screen, (0, 0, 0), tm_background_rect, border_radius=8)
    screen.blit(tm_txt, tm_text_rect)

    # End-of-round banner

    if not round_active:
        banner = big_font.render(f"TIME UP!  Score: {score}", True, WHITE)
        rect = banner.get_rect(center=(WIDTH // 2, HEIGHT // 2))
        screen.blit(banner, rect)

    if len(targets) == 0:
        task_data_update = (control_ball.pos, control_ball.raw_pos, (np.nan, np.nan), np.nan, np.nan, np.nan, trial_num, experiment_sequence[trial_num-1])
    else:
        task_data_update = (control_ball.pos, control_ball.raw_pos, targets[0].pos, targets[0].radius, targets[0].speed, targets[0].time_alive, trial_num, experiment_sequence[trial_num-1])

    if SAVE:
        try:
            log_frame(logging_buffer, skeletonData=skeleton_data_update, taskData=task_data_update, screenData=screen_state)
        except:
            log_frame(logging_buffer, skeletonData=None, taskData=task_data_update, screenData=None)
            

    pygame.display.flip()

if SAVE == True:
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_folder_path = Path(f"{save_folder}_{timestamp}")

    # Create the folder
    # save_folder_path.mkdir(parents=True, exist_ok=True)

    save_npy(logging_buffer, save_folder_path)  # save experiment data
    

    if varThresh:
        save_decoder_package(
            dec_model, dec_scaler_x, dec_scaler_y, dec_bodyPart_mask,
            feat_mask= dec_feature_mask,
            varianceThresh=True,
            base_path=f"experimentData/{save_folder_path}/Decoder"
        )
        save_decoder_package(
            reFit_model, reFit_scaler_x, reFit_scaler_y, reFit_bodyPart_mask,
            feat_mask= reFit_feature_mask,
            varianceThresh=True,
            base_path=f"experimentData/{save_folder_path}/Decoder_reFit"
        )
    else:
        save_decoder_package(
            dec_model, dec_scaler_x, dec_scaler_y, dec_bodyPart_mask,
            varianceThresh=False,
            base_path=f"experimentData/{save_folder_path}/Decoder"
        )
        save_decoder_package(
            reFit_model, reFit_scaler_x, reFit_scaler_y, reFit_bodyPart_mask,
            varianceThresh=False,
            base_path=f"experimentData/{save_folder_path}/Decoder_reFit"
        )
    print("Saved data")

    print(score)

pygame.quit()

sys.exit()


