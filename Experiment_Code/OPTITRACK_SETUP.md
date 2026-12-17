# OptiTrack Setup

How to set up the OptiTrack motion capture system and Motive for the experiment. Complete this before running a session (see [README](README.md)).

## Overview

- OptiTrack infrared cameras track reflective markers on a motion-capture suit worn by the participant and on the task monitor.
- In Motive, the participant is tracked as a **skeleton** (19 body segments, each with a 3D position and quaternion orientation) and the monitor as a **rigid body**.
- Motive streams frames over Ethernet to the experiment computer, where they are unpacked using the OptiTrack/Motive API.
 
    Note: while running the experiment my computer could only either connect to the internet or the Ethernet
## Startup
Switch on the Target3D pc housed in the prism box. (power button is located central lower third above the blue light)
Ensure the camears are on and streaming (should have blue rings around them)

## Calibration Procedure (REPEAT FOR EVERY NEW SESSION)
### Before calibrating
- Close the blinds and clear the area of bright reflective markers/objects (as much as you can)
- Make sure the cameras are set up to capture the space you want
- Enter Camera view and check for bright spots
- By right clicing a camera you can change the video type from 'Object' to 'Grayscale' which can let you visually identify bright spots. Make sure to change it back after as it increases bit rate??? CHECK THIS
- The Exposure of the camera can be changed if necessary from within the Properties tab

### Calibrating
1. If in Perspective view enter camera view by clicking the dropdown menu
2. Select the Calibration tab and click new calibration
2. Clear masks and then mask again
4. With the wand set up, start wanding
    - you want to ensure there is a much coverage as possible ensuring you also get the ground if you are tracking feet. Check picture
    - Go for large circular motions
    - Aim for 5000 samples per picture. Camera ring will turn green as it gets coverage
    - click start calculating. Aim for 'exceptional'
5.  Set the ground plane by placing the triangle on the floor


## Creating a Rigid Body

- Attach markers to your rigid body if it doesnt already have markers attached
  - If creating your own rigid body ensure the markers are asymmetrically placed
- left click and drag the mouse over all the rigid body markers 
  - make sure not to include any extra markers
- right click and press create rigid body. It will now appear under the Assets tab (right hand side of screen) as e.g. RigidBody 016.
  - right click in the Assets tab for options to rename or delete. Select the box to enable or disable the rigid body
- IMPORTANT: the streaming id of the rigid body is shown under the properties tab. If tracking this, you need to change the streaming ID in `CODE` to this value


## Creating a Skeleton (repeat everytime you start a session and put the mocap suit on)

### Changing into the suit
- Change into the mocap suit this consists of
  1. Trousers - cannot be worn over clothes.
  2. Jacket - ideally worn over a t-shirt
  3. Shoe covers - worn over shoes
  4. Head cap - long hair should be tied back, ideally into a bun
- The suit and head cap should fit snugly. If it is too loose the markers will move and the motiv software will not accuratly track the skeleton
- Take care not to wear reflective clothing which could peak out from the suit and look like a marker to the system
### Creating the skeleton
- Under the Builder tab located left of the screen select create
- Under Type select skeleton and choose the desired template
  - Baseline upper for upper body only (25 markers)
  - Baseline for full body (41 markers)
- Place markers in the locations shown by template. Try to place the markers indicated by white dots on joints or the end of bones
  - the skeleton in the template can be rotated and moved around
- Select the pose you want to create the skeleton in (default is T-Pose)
- After all the markers are placed, stand in a position such that all the markers can be seen by the cameras. 
- Select the markers on the softare ensuring not to select any additional markers 
  - This can be verified by looking at the number of markers selected displayed to the lower left of the template skeleton. It should match the markers required.
- Click create skeleton while standing in the Pose

Trouble shooting:
- If skeleton cannot be created "Markers cannot be found" and you are sure the markers are in the right position and with the right number. Check the number of skeleton instances already created as Motiv only supports 3 instances. delete old skeletons
- If marker duplicates are appearing on the motiv software it is possible one of the cameras have been nudged. Recalibrate

Tips for creating a skeleton by yourself:
   - This procedure is easiest done when one person can select the markers and the person in the mocap suit can stand and hold the pose. If you are trying this by yourself, I found it best to stand about 2 metres in front of the door directly opposite the windows looking outside.
  

## 1. Calibration REPEAT FOR EVERY NEW SESSION

[WANDING PROCEDURE, CALIBRATION QUALITY TARGET, SETTING THE GROUND PLANE, HOW OFTEN TO RECALIBRATE]

## 2. Monitor rigid body

[MARKER PLACEMENT ON MONITOR, HOW THE RIGID BODY IS CREATED IN MOTIVE, ASSET NAME USED IN CODE, PIVOT / ORIENTATION CONVENTIONS]

## 3. Participant skeleton

[MARKER SET USED (e.g. Baseline 37 / conventional upper body), MARKER PLACEMENT, CALIBRATION POSE, HOW TO CREATE THE SKELETON ASSET PER PARTICIPANT, ASSET NAME USED IN CODE]

## 4. Streaming settings (for this experiment!)

| Setting | Value |
|---|---|
| Broadcast frame data | [ON] |
| Local interface (Motive PC IP) | 192.168.0.14 |
| Up-Axis | Z-Axis  |
|  |  |
|  |  |
|  |  |
|  |  |
|  |  |

Make sure streaming is enabled
Ensure rigid bodies and/or skeletons are enabled depending on what you are using
Skeleton coordinates GLOBAL or LOCAL depending in what you use.
    LOCAL: Its parent bone, e.g. forearm relative to upper arm. The hip stays global as it has no parent bone
    GLOBAL: 0,0,0 is determined by where you place the triangle to set the ground plane

## 5. Checking the stream

Connect pc
start liveStream.py
If working will show output in terminal like: <streamingDataWorkflows.Client.MoCapData.RigidBodyData object at 0x10681ef30>
<streamingDataWorkflows.Client.MoCapData.SkeletonData object at 0x10681ee90>
42      once per frame

## Data conventions

- Quaternions are stored internally as (qw, qx, qy, qz). OptiTrack outputs (qx, qy, qz, qw); `q_convert` handles the conversion.
- [COORDINATE FRAME, UNITS (metres?), ANY TRANSFORMS APPLIED]

## Troubleshooting and notes
- When running the experiment, the live stream needs to be restarted each time the experiment restarts
- movement controls:
  - middle click pan
  - right click rotate
  - left click select
  - scroll zoom
