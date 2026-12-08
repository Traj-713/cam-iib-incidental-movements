
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # just to register 3D projection
import pandas as pd

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code/')

from multiprocessing import shared_memory

from right_hand_controller import find_screen_plane, RH_projection

import numpy as np


numDataTypes = 7
noBodyParts = 51
sharedMemShape = (noBodyParts, numDataTypes)
sharedMemoryName = "Skeleton Data"

sharedMemSize = numDataTypes * noBodyParts

try:
    shared_block_hand = shared_memory.SharedMemory(size=sharedMemSize * 8, name=sharedMemoryName, create=False)
    shared_array_hand = np.ndarray(shape=sharedMemShape, dtype=np.float64, buffer=shared_block_hand.buf)
except:
    print("no data")


def get_right_hand():
    try:
        print(shared_array_hand[27].copy())
        return shared_array_hand[27].copy()     # i think the right hand is at index 27, left hand at index 8
    except:
        return np.array([1.0,0.0,0.0,0.0,0.0,0.0,0.0])
    


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # just to register 3D projection

# --------------------------------------------------
# 2. Setup figure
# --------------------------------------------------
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# initial dummy artists
point_plot, = ax.plot([], [], [], 'ro', markersize=6, label="origin")
# we'll draw the ray as a line from p to p + v*L
ray_plot, = ax.plot([], [], [], 'b-', linewidth=2, label="ray")

# some sensible fixed limits (change as needed)
ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(-1, 1)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Real-time 3D point + projection ray")
ax.legend(loc="upper left")


# --------------------------------------------------
# 3. Animation update
# --------------------------------------------------
RAY_LENGTH = 0.7  # how long to draw the ray

def update(frame):
    # get live data
    RH_state = get_right_hand()
    p, v = RH_projection(RH_state)   

    print(f"p: {p}")
    print(f"v: {v}")

    # end of the ray
    ray_end = p + v * RAY_LENGTH

    # update point
    point_plot.set_data([p[0]], [p[1]])
    point_plot.set_3d_properties([p[2]])

    # update ray line
    ray_plot.set_data([p[0], ray_end[0]], [p[1], ray_end[1]])
    ray_plot.set_3d_properties([p[2], ray_end[2]])

    # (optional) if your data can wander out of bounds, you can
    # auto-rescale here — but that’s slower
    # ax.set_xlim(...)
    # ax.set_ylim(...)
    # ax.set_zlim(...)

    return point_plot, ray_plot


ani = FuncAnimation(fig, update, interval=50, blit=False)

plt.show()

