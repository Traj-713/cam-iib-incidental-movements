"""
This code creates the functionality to control the cursor with your right hand
the quaternion layout in this code is confusing due to the mixture of two conventions.
the optitrack system streams qx, qy, qz, qw <- this convention is used in the rest of the code base
here we use [qw,qx,qy,qz]
""" 

import sys
import numpy as np

sys.path.insert(0, '/Users/Alex/Desktop/IIB_Project/my_code_2/')
from streamingDataWorkflows.quaternions_functions import *


# Axis directions
hand_projection_axis = np.array([-1.0, 0,0, 0.0])
screen_normal = np.array([0.0, -1.0, 0.0]) 
screen_y = np.array([0.0, 0.0, 1.0])
screen_x =  np.array([1.0, 0.0, 0.0])




def find_screen_plane(screen_state):
    """
    screen_state: [ qx,qy,qz,qw, px,py,pz,]  AS SAID THIS IS THE STANDARD ORDERING. here we need to convert
    Returns orthonormal axes and origin for the screen's plane.
    """
    screen_pos = np.array(screen_state[4:7])   

    # convert to (w, x, y, z)
    screen_quat = q_normalise(q_convert(screen_state[:4]))
    # screen_quat = q_normalise(screen_state[:4])

    # Rotate global basis to get the screen's local frame

    n = qv_mult(screen_quat, screen_normal)

    uy = qv_mult(screen_quat, screen_y)

    ux = qv_mult(screen_quat, screen_x)

    return (n, uy, ux, screen_pos)


def RH_projection(RH_state):
    """
    RH_state: [qw,qx,qy,qz, px,py,pz]  (confirm ordering)
    hand_axis: which local axis of the hand to cast as a ray ("x","y","z")
    Returns (u,v) in screen's (x,y) axes with origin at screen_pos.
    """

    print(RH_state)

    RH_pos = np.asarray(RH_state[4:7], dtype=float)
    RH_quat = q_convert(np.asarray(RH_state[0:4], dtype=float))

    RH_quat = q_normalise(RH_quat)

    ray = qv_mult(RH_quat, hand_projection_axis)



    return RH_pos, ray


def RH_projection_onto_screen(RH_state, screen_state):
    """
    RH_state: [qw,qx,qy,qz, px,py,pz]  (confirm ordering)
    hand_axis: which local axis of the hand to cast as a ray ("x","y","z")
    Returns (u,v) in screen's (x,y) axes with origin at screen_pos.
    """

    (n, uy, ux, screen_pos) = find_screen_plane(screen_state)


    RH_pos = np.asarray(RH_state[4:7], dtype=float)
    RH_quat = q_convert(np.asarray(RH_state[0:4], dtype=float))

    RH_quat = q_normalise(RH_quat)

    ray = qv_mult(RH_quat, hand_projection_axis)

    t = np.dot(screen_pos - RH_pos, n) / np.dot(ray, n)

    intersection = RH_pos + t * ray

    vector_from_screen_pos = intersection - screen_pos

    intersection_screen_x_pos = np.dot(vector_from_screen_pos, ux)
    intersection_screen_y_pos = np.dot(vector_from_screen_pos, uy)



    return intersection_screen_x_pos, intersection_screen_y_pos

