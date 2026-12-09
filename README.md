# Incidental Body Movements for Cursor Control

Code for the Cambridge Part IIB project *Incidental Body Movements for Cursor Control* (Alexander Barr, supervised by Prof. Timothy O'Leary and Prof. Charles Micou).

The project asks whether the secondary upper-body movements made incidentally while reaching with the dominant arm carry enough information to control a cursor in closed loop. In the baseline condition, participants control the cursor by pointing with their dominant arm. In the decoder condition, a per-participant ridge regression decoder maps motion-capture data from the torso, head and non-dominant arm (the dominant arm is excluded) to 2D cursor position in real time. Participants are told the cursor will be disturbed, but not how.


## Repository contents

| Folder | Purpose | Use it to |
|---|---|---|
| [`Experiment_Code/`](Experiment_Code/README.md) | Runs the cursor-control task with live OptiTrack motion capture, trains the decoder and records each session | Run new participants or repeat the study |
| [`Analysis_Code/`](Analysis_Code/README.md) | Notebook reproducing every figure and result in the report, with the method and findings for each section | Check or extend the results |

Each folder has its own README, `requirements.txt` and virtual environment. The analysis can be run without the experiment hardware.

## Progress on this repository:

The analysis folder is nearly complete it just needs the pilot study section completed and a final read through 

The experiment_code folder is still in progress