import numpy as np
from multiprocessing import shared_memory
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import datetime

CURSOR_RADIUS = 20.0   # fixed, as you specified

# If you want to tweak these later, you can
SCREEN_WIDTH  = 1920
SCREEN_HEIGHT = 1080

def unix_to_hhmmss_ms(t):
    dt = datetime.datetime.utcfromtimestamp(t)
    ms = int((t - int(t)) * 1000)
    return dt.strftime(f"%H:%M:%S.") + f"{ms:03d}"

def create_task_animation():
    # Attach to shared memory: task + time
    shm_task = shared_memory.SharedMemory(name="Task_SHM")
    task_buf = np.ndarray((5,), dtype=np.float64, buffer=shm_task.buf)

    shm_time = shared_memory.SharedMemory(name="Time_SHM")
    time_buf = np.ndarray((1,), dtype=np.float64, buffer=shm_time.buf)

    fig, ax = plt.subplots()
    fig.suptitle("2D Task Animation (Cursor & Target)")

    ax.set_xlim(0, SCREEN_WIDTH)
    ax.set_ylim(SCREEN_HEIGHT, 0)  # invert y-axis so (0,0) is top-left
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")

    cx, cy, tx, ty, tr = task_buf

    cursor_circle = Circle((cx, cy), CURSOR_RADIUS,
                           fill=False, linewidth=2)
    ax.add_patch(cursor_circle)

    target_circle = Circle((tx, ty), tr,
                           fill=False, linewidth=2, color='red')
    ax.add_patch(target_circle)

    cursor_center_dot, = ax.plot([cx], [cy], 'o', markersize=3)
    target_center_dot, = ax.plot([tx], [ty], 'o', markersize=3)

    # Time overlay in axes coordinates
    time_text = ax.text(0.02 * SCREEN_WIDTH,
                        0.05 * SCREEN_HEIGHT,
                        "",
                        fontsize=10,
                        color='black')

    def cursor_fully_inside_target(cx, cy, cr, tx, ty, tr):
        """
        Returns True if the cursor circle is completely inside the target circle.
        Geometrically: distance(center_cursor, center_target) + cr <= tr
        """
        dx = cx - tx
        dy = cy - ty
        dist = np.hypot(dx, dy)
        return dist + cr <= tr

    def update(frame):
        cx, cy, tx, ty, tr = task_buf

        cursor_circle.center = (cx, cy)
        cursor_circle.radius = CURSOR_RADIUS

        target_circle.center = (tx, ty)
        target_circle.radius = tr

        if cursor_fully_inside_target(cx, cy, CURSOR_RADIUS, tx, ty, tr):
            target_circle.set_color('green')
        else:
            target_circle.set_color('red')

        cursor_center_dot.set_data([cx], [cy])
        target_center_dot.set_data([tx], [ty])

        # Time text update
        t = float(time_buf[0])
        hms_ms = unix_to_hhmmss_ms(t)
        time_text.set_text(f"time = {hms_ms}")

        return cursor_circle, target_circle, cursor_center_dot, target_center_dot, time_text

    anim = FuncAnimation(
        fig,
        update,
        interval=16,   # ~60 FPS
        blit=False
    )

    plt.show()

    shm_task.close()
    shm_time.close()


if __name__ == "__main__":
    create_task_animation()
