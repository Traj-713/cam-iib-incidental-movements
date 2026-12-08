## Data

The raw dataset holds one folder per participant per session named `P##_<handedness><session><flags>_<timestamp>`, as produced by `Experiment_Code`. To analyse the data, it needs to be converted into a different format. This is accomplished by passing 

- `data/main_dataset.joblib` is the organised dataset used by all analyses. If it is missing, run the `dataset_creator()` cell in Section 2 of the notebook to rebuild it.

### Dataset structure

A nested dictionary keyed by participant ID:

- **Participant:** `metadata` (base ID, handedness, session, suspicious, noisy), summary proportions (decoder/ReFIT popped and stuck), and a list of `trials`.
- **Trial:** `trial_id` (1-16), `control_label` (`baseline`, `decoder` or `refit`), flags, and a list of `targets`.
- **Target:** flags (`stuck`, `popped`) and metrics (time to target, approach speed, path efficiency, steady-state error, dial-in time, time in target, overshoot; `NaN` if stuck).