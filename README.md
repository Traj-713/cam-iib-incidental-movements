# Incidental Body Movements for Cursor Control

This repository contains all the code required to run the experiment (`Experiment_Code` ) and perform the analysis (`Analysis_Code`) completed for my Cambridge IIB project: Incidental Body Movements for Cursor Control supervised by Prof. Timothy O'Leary and Charles Micou.

The project asks whether incidental upper-body movements made while reaching with the dominant arm to control a cursor to a target on a screen carry enough information to control a cursor in closed loop. In the baseline condition, participants control the cursor by pointing with their dominant arm. In the decoder condition, a per-participant ridge regression decoder maps motion-capture data from the torso, head and non-dominant arm (the dominant arm is excluded) to 2D cursor position in real time. Participants are told the cursor will be disturbed, but not how.


## Repository contents

| Folder | Purpose |  |
|---|---|---|
| [`Experiment_Code/`](Experiment_Code/README.md) | Contains all the code required to run the experiment including the simulator used to check the decoder's offline performance |  |
| [`Analysis_Code/`](Analysis_Code/README.md) | Contains a notebook reproducing every figure and result in the report, with the method and findings for each section. |  |

Each folder has its own README, `requirements.txt`. The analysis can be run without the experiment hardware.

## Progress on this repository:

The analysis folder is nearly complete it just needs the pilot study section completed and a final read through 

The experiment_code folder is still in progress

Pictures and more explanation should be added to this top layer ReadME
