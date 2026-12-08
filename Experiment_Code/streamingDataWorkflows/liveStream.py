"""
Functionality to simulate the streaming of rigid body data from motive by feeding each frame 
"""
# import python specific libraries
import sys
import numpy as np
from multiprocessing import shared_memory
# add base dir to system path

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code_2/')
# import my libraries
from streamingDataWorkflows.Client.PythonSample import fetchMotiveData

print("Program started")
print("Live stream script launched!")

SHARED_MEM_NAME = "Motiv Dump"
                                                # 51 skeleton segments and 1 screen, 7 dimensions per segment, 8 bits
shared_block = shared_memory.SharedMemory(size=52 * 7 * 8, name=SHARED_MEM_NAME, create=True)
shared_array = np.ndarray(shape=(52, 7), dtype=np.float64, buffer=shared_block.buf)

# this function fetches data from motive and dumps data in the shared memory
fetchMotiveData(shared_array_pass=shared_array, shared_block_pass=shared_block)


print("Program ended successfully")
shared_block.close()
shared_memory.SharedMemory(name="Motiv Dump").unlink()