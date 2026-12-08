
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import time
import sys


sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code/')

from multiprocessing import shared_memory

from right_hand_controller import RH_projection_onto_screen

import numpy as np


SHARED_MEM_NAME = "Screen Data"

try:
    shared_block_screen = shared_memory.SharedMemory(size=7 * 8, name=SHARED_MEM_NAME, create=False)
    shared_array_screen = np.ndarray(shape=(7,), dtype=np.float64, buffer=shared_block_screen.buf)
except:
    print("no data for screen")

def get_screen_state():
    try:
        # print(shared_array_screen.copy())
        return shared_array_screen.copy()
    except:
        # print(np.array([1.0,0.0,0.0,0.0,0.0,0.0,0.0]))
        return np.array([-0.01936739, -0.02797281, -0.05479725, -0.99791771, -0.12771836,  1.60809827,
  1.40349996])



numDataTypes = 7
noBodyParts = 51
sharedMemShape = (noBodyParts, numDataTypes)
sharedMemoryName = "Skeleton Data"

sharedMemSize = numDataTypes * noBodyParts

try:
    shared_block_hand = shared_memory.SharedMemory(size=sharedMemSize * 8, name=sharedMemoryName, create=False)
    shared_array_hand = np.ndarray(shape=sharedMemShape, dtype=np.float64, buffer=shared_block_hand.buf)
except:
    print("no data for skeleton")


def get_right_hand():
    try:
        # print(shared_array_hand[27].copy())
        return shared_array_hand[27].copy()     # i think the right hand is at index 27, left hand at index 8
    except:
        return np.array([1.0,0.0,0.0,0.0,0.0,0.0,0.0])
    


fig, ax = plt.subplots()
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.5)
ax.set_aspect('equal')
ax.grid(True)

point, = ax.plot([], [], 'ro', markersize=30)

# --- Animation update function ---
def update(frame):

    screen_state = get_screen_state()
    rh_state = get_right_hand()
    x, y = RH_projection_onto_screen(rh_state, screen_state)
    point.set_data([x], [y])
    return point,

# --- Create animation ---
ani = animation.FuncAnimation(
    fig, update, interval=50, blit=True  # update every 50 ms
)

plt.show()