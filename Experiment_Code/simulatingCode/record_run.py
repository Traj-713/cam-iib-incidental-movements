"""
replay_recorder.py
==================
Replays a participant .npy file with the exact game visuals from the experiment,
and optionally records to an MP4 via OpenCV.

Controls:
  SPACE         : play / pause
  , / .         : step back / forward 1 frame (while paused)
  LEFT / RIGHT  : seek -1 s / +1 s
  B / F         : seek -5 s / +5 s
  HOME / END    : jump to start / end
  ESC           : quit

Recording:
  Set RECORD = True and OUTPUT_PATH before running.
  The script renders every frame at a fixed FPS to the video regardless of
  playback speed; the video always plays back at RECORD_FPS.

Dependencies:
  pip install pygame numpy opencv-python
"""

import sys
import math
import random
import numpy as np
import pygame
import cv2
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
#  USER CONFIG  – edit these before running
# ─────────────────────────────────────────────────────────────────

FILEPATH = "/Users/Alex/Desktop/IIB_Project/my_code_2/MainData/P04_r1_20260310-174044/participant_data.npy"

RECORD        = True            # set False to just watch
OUTPUT_PATH   = "replay_out.mp4"
RECORD_FPS    = 120              # frame-rate of the output video

MONITOR_INDEX = 0               # which display to use (0 = primary)
PLAYBACK_SPEED_DEFAULT = 1.0    # starting speed

# Override resolution (set None to use the monitor's native size)
FORCE_WIDTH  = 1920
FORCE_HEIGHT = 1200

# ─────────────────────────────────────────────────────────────────
#  COLUMN LAYOUT  (must match your logging_buffer schema)
#  Columns: time | skeleton(19 parts × 7) | task(10) | screen(7)
# ─────────────────────────────────────────────────────────────────

BODY_PARTS = [
    "Pelvis","Ab","Chest","Neck","Head",
    "LShoulder","LUArm","LFArm","LHand",
    "RShoulder","RUArm","RFArm","RHand",
    "LThigh","LShin","LFoot",
    "RThigh","RShin","RFoot",
]
SKELETON_VARS_PER_PART = 7   # [qx,qy,qz,qw, px,py,pz]

# Task columns (indices into the task slice):
# 0  ControlBall_pos_x
# 1  ControlBall_pos_y
# 2  ControlBall_pos_Rx   (raw)
# 3  ControlBall_pos_Ry
# 4  Target_pos_x
# 5  Target_pos_y
# 6  Target_radius
# 7  Target_speed
# 8  Time_to_Pop  (time_alive of target)
# 9  Trial_Number

IDX_CB_X   = 0
IDX_CB_Y   = 1
IDX_TX     = 4
IDX_TY     = 5
IDX_TRAD   = 6
IDX_TSPD   = 7
IDX_TALIVE = 8
IDX_TRIAL  = 9

# ─────────────────────────────────────────────────────────────────
#  GAME VISUAL CONSTANTS  (copied from game_experiment.py)
# ─────────────────────────────────────────────────────────────────

GREY      = (200, 200, 200)
BLACK     = (0,   0,   0)
WHITE     = (255, 255, 255)
MAGENTA   = (170, 68,  153)
GREEN     = (68,  170, 153)

CURSOR_RADIUS  = 20
TARGET_RADIUS  = 60
TARGET_LIFETIME = 5.0

# ─────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────

PLAYBACK_SPEED_MIN = 0.25
PLAYBACK_SPEED_MAX = 8.0


class NpyReplay:
    def __init__(self, filepath):
        self.data = np.load(filepath)
        assert self.data.ndim == 2 and self.data.shape[0] >= 2

        n_skel = len(BODY_PARTS) * SKELETON_VARS_PER_PART
        self.IDX_TIME          = 0
        self.IDX_SKEL_START    = 1
        self.IDX_SKEL_END      = 1 + n_skel
        self.IDX_TASK_START    = self.IDX_SKEL_END
        self.IDX_TASK_END      = self.IDX_TASK_START + 10   # 10 task columns
        self.IDX_SCREEN_START  = self.IDX_TASK_END

        self.timestamps  = self.data[:, self.IDX_TIME].astype(float)
        self.idx         = 0
        self.paused      = False
        self.speed       = PLAYBACK_SPEED_DEFAULT
        self.virtual_time = float(self.timestamps[0])

    # ── playback controls ──────────────────────────────────────

    def clamp(self):
        self.idx = int(np.clip(self.idx, 0, len(self.data) - 1))
        self.virtual_time = float(self.timestamps[self.idx])

    def toggle_pause(self):  self.paused = not self.paused
    def step_frames(self, n): self.idx += int(n); self.clamp()
    def jump_start(self):  self.idx = 0;                  self.clamp()
    def jump_end(self):    self.idx = len(self.data) - 1; self.clamp()
    def set_speed(self, s): self.speed = float(np.clip(s, PLAYBACK_SPEED_MIN, PLAYBACK_SPEED_MAX))

    def seek_seconds(self, s):
        target_t = self.virtual_time + s
        i = int(np.searchsorted(self.timestamps, target_t, side="left"))
        self.idx = int(np.clip(i, 0, len(self.data) - 1))
        self.virtual_time = float(self.timestamps[self.idx])

    def update(self, dt_real):
        if self.paused:
            return
        self.virtual_time += dt_real * self.speed
        n = len(self.timestamps)
        while self.idx < n - 1 and self.timestamps[self.idx] < self.virtual_time:
            self.idx += 1
        if self.idx >= n - 1:
            self.idx = n - 1
            self.virtual_time = float(self.timestamps[self.idx])
            self.paused = True

    def get_frame(self):
        row  = self.data[self.idx]
        task = row[self.IDX_TASK_START:self.IDX_TASK_END].astype(float)
        return task

    @property
    def total_frames(self): return len(self.data)
    @property
    def done(self): return self.paused and self.idx >= len(self.data) - 1


# ─────────────────────────────────────────────────────────────────
#  DRAW HELPERS
# ─────────────────────────────────────────────────────────────────

def draw_hud(surface, font, score, round_counter, num_rounds, trial_num, last_timer, width, height):
    # REMAINING counts down: starts at num_rounds, decrements on each pop
    targets_left = max(0, num_rounds - round_counter)
    score_text  = f"SCORE: {score}"
    remain_text = f"REMAINING: {targets_left}"
    trial_text  = f"TRIAL: {int(math.ceil(trial_num))}"
    timer_text  = f"{abs(last_timer):.2f}"

    # Positions match the original game layout at 1920x1200:
    #   REMAINING  – top-left  (10, 10)
    #   TRIAL      – top-right (width-10, 10)
    #   SCORE      – bottom-right (width-10, height-64)
    #   TIMER      – bottom-left  (10, height-64)
    pad = 10
    for text, anchor, corner in [
        # (remain_text, "tl", (10,          10)),
        (trial_text,  "tr", (width - 10,  10)),
        # (score_text,  "tr", (width - 10,  height - 64)),
        (timer_text,  "bl", (10,          height - 10)),
    ]:
        surf = font.render(text, True, WHITE)
        rect = surf.get_rect()
        if anchor == "tr":
            rect.topright   = corner
        elif anchor == "tl":
            rect.topleft    = corner
        elif anchor == "bl":
            rect.bottomleft = corner

        bg = pygame.Rect(rect.left - pad, rect.top - pad,
                         rect.width + 2*pad, rect.height + 2*pad)
        pygame.draw.rect(surface, BLACK, bg, border_radius=8)
        surface.blit(surf, rect)


def draw_rec_indicator(surface, font, width):
    """Blinking REC dot in top-left."""
    ticks = pygame.time.get_ticks()
    if (ticks // 500) % 2 == 0:
        pygame.draw.circle(surface, (220, 30, 30), (22, 22), 9)
    lbl = font.render("REC", True, (220, 30, 30))
    surface.blit(lbl, (36, 14))


# ─────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    filepath = Path(FILEPATH)
    if not filepath.exists():
        print(f"ERROR: file not found: {filepath}")
        sys.exit(1)

    replay = NpyReplay(str(filepath))
    print(f"Loaded {replay.total_frames} frames from {filepath.name}")

    # ── pygame init ──────────────────────────────────────────────
    pygame.init()
    clock = pygame.time.Clock()
    displays = pygame.display.get_desktop_sizes()
    idx = min(MONITOR_INDEX, len(displays) - 1)

    if FORCE_WIDTH and FORCE_HEIGHT:
        WIDTH, HEIGHT = FORCE_WIDTH, FORCE_HEIGHT
    else:
        WIDTH, HEIGHT = displays[idx]

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Replay Recorder")

    font = pygame.font.SysFont("Verdana", 64, bold=True)
    small_font = pygame.font.SysFont(None, 22)

    BIG_R  = (HEIGHT - 100) // 2
    CENTRE = np.array((WIDTH // 2, HEIGHT // 2 - 40))

    # ── video writer ─────────────────────────────────────────────
    writer = None
    if RECORD:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, RECORD_FPS, (WIDTH, HEIGHT))
        print(f"Recording to {OUTPUT_PATH} at {RECORD_FPS} fps")

    # ── game-state trackers (reconstructed from data) ────────────
    score         = 0
    round_counter = 0
    NUM_ROUNDS    = 10
    last_timer    = TARGET_LIFETIME

    prev_trial     = -1
    prev_target_xy = (None, None)

    step_timer = 0.0
    STEP_DELAY = 0.05

    # ── main loop ────────────────────────────────────────────────
    running = True
    while running:
        dt_real = clock.tick(120 if not RECORD else RECORD_FPS) / 1000.0
        step_timer += dt_real

        # ---- events ----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    replay.toggle_pause()
                elif event.key == pygame.K_LEFT:
                    replay.paused = True; replay.seek_seconds(-1.0)
                elif event.key == pygame.K_RIGHT:
                    replay.paused = True; replay.seek_seconds(1.0)
                elif event.key == pygame.K_b:
                    replay.paused = True; replay.seek_seconds(-5.0)
                elif event.key == pygame.K_f:
                    replay.paused = True; replay.seek_seconds(5.0)
                elif event.key == pygame.K_HOME:
                    replay.paused = True; replay.jump_start()
                elif event.key == pygame.K_END:
                    replay.paused = True; replay.jump_end()

        keys = pygame.key.get_pressed()
        if keys[pygame.K_PERIOD] or keys[pygame.K_COMMA]:
            replay.paused = True
            if step_timer >= STEP_DELAY:
                replay.step_frames(1 if keys[pygame.K_PERIOD] else -1)
                step_timer = 0.0
        else:
            step_timer = STEP_DELAY

        # ---- advance playback ----
        replay.update(dt_real)

        # ---- read current frame ----
        task = replay.get_frame()

        cb_x    = float(task[IDX_CB_X])
        cb_y    = float(task[IDX_CB_Y])
        tx      = float(task[IDX_TX])
        ty      = float(task[IDX_TY])
        t_rad   = float(task[IDX_TRAD])
        t_alive = float(task[IDX_TALIVE])
        trial_n = float(task[IDX_TRIAL])

        t_rad_draw = int(t_rad) if not math.isnan(t_rad) else TARGET_RADIUS

        # detect trial change → reset counters
        if int(trial_n) != prev_trial:
            # score         = 0
            round_counter = 0
            prev_trial    = int(trial_n)
            prev_target_xy = (None, None)

        # detect pop: target position changes from one valid position to another
        target_visible = not (math.isnan(tx) or math.isnan(ty))
        curr_xy = (round(tx, 1), round(ty, 1)) if target_visible else (None, None)

        prev_valid = prev_target_xy[0] is not None
        if target_visible and prev_valid and curr_xy != prev_target_xy:
            score         += 1
            round_counter += 1

        prev_target_xy = curr_xy

        # target colour: magenta normally, lerp toward lighter green while cursor is inside
        if target_visible:
            dx = cb_x - tx
            dy = cb_y - ty
            touching = (dx*dx + dy*dy) <= (t_rad_draw - CURSOR_RADIUS) ** 2
            if touching and not math.isnan(t_alive):
                frac = min(t_alive / (TARGET_LIFETIME * 0.5), 1.0)
                make_white = int(frac * 100)
                t_colour = (
                    min(GREEN[0] + make_white // 2, 255),
                    min(GREEN[1] + make_white // 3, 255),
                    min(GREEN[2] + make_white // 3, 255),
                )
            else:
                t_colour = MAGENTA
        else:
            t_colour = MAGENTA

        # timer display value
        if target_visible and not math.isnan(t_alive):
            last_timer = max(0.0, TARGET_LIFETIME - t_alive)
        else:
            last_timer = 0.0

        # ─── DRAW ────────────────────────────────────────────────

        screen.fill(GREY)
        pygame.draw.circle(screen, WHITE, tuple(CENTRE), BIG_R)

        # target
        if target_visible:
            pygame.draw.circle(screen, t_colour, (int(tx), int(ty)), t_rad_draw)

        # cursor
        if not (math.isnan(cb_x) or math.isnan(cb_y)):
            pygame.draw.circle(screen, BLACK, (int(cb_x), int(cb_y)), CURSOR_RADIUS)

        # HUD
        draw_hud(screen, font, score, round_counter, NUM_ROUNDS,
                 trial_n, last_timer, WIDTH, HEIGHT)

        # progress bar at bottom
        progress = replay.idx / max(replay.total_frames - 1, 1)
        bar_w = int(WIDTH * progress)
        pygame.draw.rect(screen, (80, 80, 80), (0, HEIGHT - 6, WIDTH, 6))
        pygame.draw.rect(screen, WHITE,        (0, HEIGHT - 6, bar_w, 6))

        if RECORD and writer:
            draw_rec_indicator(screen, small_font, WIDTH)

        pygame.display.flip()

        # ─── RECORD ──────────────────────────────────────────────
        if RECORD and writer:
            # pygame surface → numpy → BGR for OpenCV
            frame_rgb = pygame.surfarray.array3d(screen)        # (W, H, 3)
            frame_rgb = np.transpose(frame_rgb, (1, 0, 2))      # → (H, W, 3)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)

        if replay.done and RECORD:
            print("Reached end of replay — stopping.")
            running = False

    # ── cleanup ──────────────────────────────────────────────────
    if writer:
        writer.release()
        print(f"Saved: {OUTPUT_PATH}")

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()