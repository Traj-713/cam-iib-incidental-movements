# Incidental Body Movements for Cursor Control

Code for the Cambridge Part IIB project *Incidental Body Movements for Cursor Control* (Alexander Barr, supervised by Prof. Timothy O'Leary and Prof. Charles Micou).

The project asks whether the secondary upper-body movements made incidentally while reaching with the dominant arm carry enough information to control a cursor in closed loop. In the baseline condition, participants control the cursor by pointing with their dominant arm. In the decoder condition, a per-participant ridge regression decoder maps motion-capture data from the torso, head and non-dominant arm (the dominant arm is excluded) to 2D cursor position in real time. Participants are told the cursor will be disturbed, but not how.

Report: [LINK OR REFERENCE TO REPORT]

**Maybe explain some of the theory??**

## Repository contents

| Folder | Purpose | Use it to |
|---|---|---|
| [`Experiment_Code/`](Experiment_Code/README.md) | Runs the cursor-control task with live OptiTrack motion capture, trains the decoder and records each session | Run new participants or repeat the study |
| [`Analysis_Code/`](Analysis_Code/README.md) | Notebook reproducing every figure and result in the report, with the method and findings for each section | Check or extend the results |

Each folder has its own README, `requirements.txt` and virtual environment. The analysis can be run without the experiment hardware.

## How data moves between them

```
Experiment_Code  ──►  one folder per session (P##_<handedness><session><flags>_<timestamp>)
                                │
                                ▼
Analysis_Code (RAW_DIR)  ──►  main_dataset.joblib  ──►  report figures
```

## Data

The raw data is not included in this repository.

[DATA LINK (e.g. Apollo / Zenodo DOI), or "Available on request from the authors, subject to ethics approval".]


## Data

The raw dataset holds one folder per participant per session named `P##_<handedness><session><flags>_<timestamp>`, as produced by `Experiment_Code`. To analyse the data, it needs to be converted into a different format. This is accomplished by passing 

- `data/main_dataset.joblib` is the organised dataset used by all analyses. If it is missing, run the `dataset_creator()` cell in Section 2 of the notebook to rebuild it.

### Dataset structure

A nested dictionary keyed by participant ID:

- **Participant:** `metadata` (base ID, handedness, session, suspicious, noisy), summary proportions (decoder/ReFIT popped and stuck), and a list of `trials`.
- **Trial:** `trial_id` (1-16), `control_label` (`baseline`, `decoder` or `refit`), flags, and a list of `targets`.
- **Target:** flags (`stuck`, `popped`) and metrics (time to target, approach speed, path efficiency, steady-state error, dial-in time, time in target, overshoot; `NaN` if stuck).

## Licence

[LICENCE, e.g. MIT - see `LICENSE`] - what is this??

## Citation

[CITATION OR REPORT REFERENCE]
