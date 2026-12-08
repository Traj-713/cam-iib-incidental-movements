
import sys
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.animation as animation
import pandas as pd

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code/')

from multiprocessing import shared_memory

from right_hand_controller import find_screen_plane, RH_projection_onto_screen

import numpy as np


# # shared memory for screen
SHARED_MEM_NAME = "Screen Data"

try:
    shared_block_screen = shared_memory.SharedMemory(size=7 * 8, name=SHARED_MEM_NAME, create=False)
    shared_array_screen = np.ndarray(shape=(7,), dtype=np.float64, buffer=shared_block_screen.buf)
except:
    print("no data for screen")

# # shared memory for skeleton data
# numDataTypes = 7
# noBodyParts = 51
# sharedMemShape = (noBodyParts, numDataTypes)
# sharedMemoryName = "Skeleton Data"

# sharedMemSize = numDataTypes * noBodyParts
# shared_block_hand = shared_memory.SharedMemory(size=sharedMemSize * 8, name=sharedMemoryName, create=False)
# shared_array_hand = np.ndarray(shape=sharedMemShape, dtype=np.float64, buffer=shared_block_hand.buf)

# def get_right_hand():
#     return shared_array_hand[27].copy()     # i think the right hand is at index 27, left hand at index 8



def get_screen_state():
    try:
        # print(shared_array_screen.copy())
        return shared_array_screen.copy()
    except:
        # print(np.array([1.0,0.0,0.0,0.0,0.0,0.0,0.0]))
        return np.array([-0.01936739, -0.02797281, -0.05479725, -0.99791771, -0.12771836,  1.60809827,
  1.40349996])





fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(-1, 1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Screen plane (live)')

# We'll draw:
# - a polygon (4 corner points) for the screen
# - 3 quivers for axes
screen_poly = None
quiver_x = None
quiver_y = None
quiver_n = None

# size of the displayed screen rectangle (just for viz), in metres

SCREEN_WIDTH  = 0.5
SCREEN_HEIGHT = 0.3

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Screen plane (live)")

# we'll keep these as globals we can update
screen_patch = None
arrow_x = None
arrow_y = None
arrow_n = None

def init():
    global screen_patch, arrow_x, arrow_y, arrow_n

    # dummy quad at origin
    quad = [[0,0,0],
            [0,0,0],
            [0,0,0],
            [0,0,0]]
    screen_patch = Poly3DCollection([quad], alpha=0.4, facecolor='cyan')
    ax.add_collection3d(screen_patch)

    # make 3 dummy quivers (we'll remove/redraw inside animate)
    # easiest way: just set some axis limits now
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    return [screen_patch]

# print(f"n: = {n}")
# print(f"y: = {uy}")
# print(f"ux: = {ux}")
def animate(frame):
    global screen_patch, arrow_x, arrow_y, arrow_n

    state = get_screen_state()
    (n, uy, ux, c) = find_screen_plane(state)

    # c is top-left
    p_tl = c
    p_tr = c + ux * SCREEN_WIDTH
    p_bl = c - uy * SCREEN_HEIGHT
    p_br = c - uy * SCREEN_HEIGHT + ux * SCREEN_WIDTH

    # update polygon
    verts = [[p_tl, p_tr, p_br, p_bl]]
    screen_patch.set_verts(verts)

    # remove old arrows
    if arrow_x is not None:
        arrow_x.remove()
    if arrow_y is not None:
        arrow_y.remove()
    if arrow_n is not None:
        arrow_n.remove()

    axis_len = 0.4

    # X (right) along the top edge
    arrow_x = ax.quiver(
        c[0], c[1], c[2],
        ux[0], ux[1], ux[2],
        length=axis_len, normalize=True, color='r'
    )

    # Y (up) from the top-left
    arrow_y = ax.quiver(
        c[0], c[1], c[2],
        uy[0], uy[1], uy[2],
        length=axis_len, normalize=True, color='g'
    )

    # normal straight from the function
    arrow_n = ax.quiver(
        c[0], c[1], c[2],
        n[0], n[1], n[2],
        length=axis_len, normalize=True, color='b'
    )

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_zlim(-2, 2)

    ax.set_xlim(c[0] - 0.6, c[0] + 0.6)
    ax.set_ylim(c[1] - 0.6, c[1] + 0.6)
    ax.set_zlim(c[2] - 0.6, c[2] + 0.6)
    ax.set_title(f"Screen @ {c.round(2)}")

    return [screen_patch, arrow_x, arrow_y, arrow_n]

ani = animation.FuncAnimation(
    fig,
    animate,
    init_func=init,
    interval=50,
    blit=False
)

plt.show()