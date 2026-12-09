# OptiTrack Setup

How to set up the OptiTrack motion capture system and Motive for the experiment. Complete this before running a session (see [README](README.md)).

## Overview

- OptiTrack infrared cameras track reflective markers on a motion-capture suit worn by the participant and on the task monitor.
- In Motive, the participant is tracked as a **skeleton** (19 body segments, each with a 3D position and quaternion orientation) and the monitor as a **rigid body**.
- Motive streams frames over Ethernet to the experiment computer, where they are unpacked using the OptiTrack/Motive API.
- A dedicated streaming process writes each frame to shared memory; the main experiment process reads the latest frame from there.

## Hardware

- Cameras: [NUMBER, MODEL, PLACEMENT]
- Motion-capture suit and markers: [SUIT SIZE(S), MARKER TYPE]
- Monitor: [MODEL], 60 Hz refresh, with [NUMBER] markers attached for the rigid body
- Network: [MOTIVE PC AND EXPERIMENT PC CONNECTED VIA ETHERNET; SWITCH / DIRECT CABLE]

## Software

- Motive [VERSION]
- [STREAMING SDK / API AND VERSION, e.g. NatNet SDK]

## 1. Calibration

[WANDING PROCEDURE, CALIBRATION QUALITY TARGET, SETTING THE GROUND PLANE, HOW OFTEN TO RECALIBRATE]

## 2. Monitor rigid body

[MARKER PLACEMENT ON MONITOR, HOW THE RIGID BODY IS CREATED IN MOTIVE, ASSET NAME USED IN CODE, PIVOT / ORIENTATION CONVENTIONS]

## 3. Participant skeleton

[MARKER SET USED (e.g. Baseline 37 / conventional upper body), MARKER PLACEMENT, CALIBRATION POSE, HOW TO CREATE THE SKELETON ASSET PER PARTICIPANT, ASSET NAME USED IN CODE]

## 4. Streaming settings

| Setting | Value |
|---|---|
| Broadcast frame data | [ON] |
| Local interface (Motive PC IP) | [IP] |
| Transmission type | [Unicast / Multicast] |
| Command port | [PORT] |
| Data port | [PORT] |
| Up axis | [Y / Z] |
| Skeleton coordinates | [Global / Local] |
| Frame rate | 120 Hz |

Where these are set in the experiment code: [FILE AND VARIABLE NAMES]

## 5. Checking the stream

[HOW TO CONFIRM DATA IS ARRIVING BEFORE STARTING A SESSION, e.g. a test script, expected output]

## Data conventions

- Quaternions are stored internally as (qw, qx, qy, qz). OptiTrack outputs (qx, qy, qz, qw); `q_convert` handles the conversion.
- [COORDINATE FRAME, UNITS (metres?), ANY TRANSFORMS APPLIED]

## Troubleshooting

[COMMON PROBLEMS, e.g. marker occlusion, skeleton swapping, no data received, firewall blocking ports]
