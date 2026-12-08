# Analysis Code

`analysis_pipeline.ipynb` reproduces the findings shown in the report. Each section of the notebook explains its method and summarises its findings; this README covers setup, data and running.

## Folder structure

```
Analysis_Code/
├── analysis_pipeline.ipynb      # reproduces all report figures
├── requirements.txt
├── src/                         # analysis modules imported by the notebook
├── data/
│   ├── MainData_RAW/            # raw per-session recordings
│   │   └── participant_data_col_name_idx.csv
│   └── main_dataset.joblib      # organised dataset (built from MainData_RAW)
└── figures/                     # saved figures (when SAVE_FIGS = True)
```

The notebook uses paths relative to `Analysis_Code/` (`from src...`, `data/...`), so run it with `Analysis_Code/` as the working directory.

## Setup

Requires Python 3.14.0
Creating Virtual Environment

```bash
cd Project_Code/Analysis_Code

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**VS Code:** open `Analysis_Code/` itself (File → Open Folder) so the `.venv` is detected automatically. If you open `Project_Code/` instead, select the interpreter manually with **Python: Select Interpreter → Enter interpreter path** and paste the full path to `Analysis_Code/.venv/bin/python` (Windows: `.venv\Scripts\python.exe`).

## Data

[CHECK THIS: state whether raw data is included, available on request, or hosted elsewhere, and any participant-consent restrictions.]

- `data/MainData_RAW/` holds one folder per session, named `P##_<hand><session><flags>_<timestamp>`, as produced by `Experiment_Code`.
- `data/main_dataset.joblib` is the organised dataset used by all analyses. If it is missing, run the `dataset_creator()` cell in Section 2 of the notebook to rebuild it.

### Dataset structure

A nested dictionary keyed by participant ID:

- **Participant:** `metadata` (base ID, handedness, session, suspicious, noisy), summary proportions (decoder/ReFIT popped and stuck), and a list of `trials`.
- **Trial:** `trial_id` (1-16), `control_label` (`baseline`, `decoder` or `refit`), flags, and a list of `targets`.
- **Target:** flags (`stuck`, `popped`) and metrics (time to target, approach speed, path efficiency, steady-state error, dial-in time, time in target, overshoot; `NaN` if stuck).

### Trial structure

| Trials | Condition | Use |
|---|---|---|
| Practice (×5) | - | Discarded, not recorded in the dataset |
| 1-5 | Baseline | Decoder training data; excluded from analysis |
| 7, 9, 11, 13, 15 | Baseline | Analysed |
| 6, 8, 10, 12, 14 | Decoder | Analysed |
| 16 | ReFIT | Analysed |

### Participant subsets

| Subset | Function | Description |
|---|---|---|
| Main | `get_main_participants` | 15 participants used for the primary analysis |
| Naive / Suspicious | `get_naive_participants`, `get_suspicious_participants` | Main participants split by whether they investigated the control mapping |
| Follow-up | `get_followup_participants` | P05 and P13, initial and follow-up sessions |
| Outlier | `get_outlier_participants` | Noisy recordings analysed separately (e.g. P16) |

## Running

Open `analysis_pipeline.ipynb`, select the `Python (ibm-analysis)` kernel and run all cells. Configuration is in Section 1:

| Parameter | Default | Effect |
|---|---|---|
| `DATA_PATH` | `data/main_dataset.joblib` | Dataset location |
| `SAVE_FIGS` | `True` | Save figures to `figures/` |

[CHECK THIS: approximate run time for the full notebook, and which cells are slow (e.g. dataset creation, held-out testing).]

## Notebook to report map

| Notebook section | Report section | Saved figure(s) |
|---|---|---|
| 4.1 Overview | 4.1 | `41_pointclouds` |
| 4.2.1 Baseline spatial analysis | 4.2.1 | `421_SA_baseline`, `421_SA_baseline_cursor_MDE_overlay` |
| 4.2.2 Decoder spatial analysis | 4.2.2 | `422_SA_decoder` |
| 4.2.3 Motion plot | 4.2.3 | `423_SA_motion_plot` |
| 4.3 Trajectory analysis | 4.3 | `43_TA_single_trajectory`, `43_TA_single_participant_trajectories` |
| 4.3.1 Combining participants | 4.3.1 | `431_TA_baseline_vs_decoder`, `431_TA_baseline_vs_decoder_with_overlay` |
| 4.3.2 Effect of practice | 4.3.2 | `432_TA_effect_of_practice` |
| 4.3.3 Two-participant comparison | 4.3.3 | `433_TA_participant_comparison` |
| 4.4 Decoder analysis | 4.4.1 | `441_decoder_analysis_bar`, `441_decoder_analysis`, `441_decoder_weights_heatmap` |
| 4.5 Questionnaire | 4.5 | `45_fatigue_analysis`, `45_questionnaire_ratings` |
| 4.6 Naive vs suspicious | 4.6 | `46_SUS_body_pointclouds`, `461_TA_sus_vs_naive`, `461_TA_sus_vs_naive_with_overlay`, `462_SUS_effect_of_practice`, `462_movement_variance_across_trials`, `463_SUS_decoder_comparison` |
| 5 Follow-up | 5 | `5_TA_followup`, `5_decoder_followup_comparison`, `5_followup_body_pointclouds` |
| 6 ReFIT | 6 | `6_RF_decoder_comparison`, `6_TA_reFIT`, `6_RF_effect_on_error_and_stuck` |
| 7 Outliers | 7 | `7_outlier_trajectory_plots`, `7_TA_outlier` |

[CHECK THIS: confirm the report section numbers match.]

## Differences from the report

- **Movement variance across trials (4.6.2):** the report excluded right-arm segments for all participants. The notebook correctly excludes the left arm for left-handed participants, so this figure differs slightly from the report.
- **Motion plot (4.2.3):** the report used the displayed cursor position (bounded by the arena edge). `raw_cursor_position=False` reproduces it; set it to `True` to use the raw position, as the rest of the analysis does.
- **Held-out decoder results (4.4):** two anomalous folds (P02, P12) are removed, and follow-up sessions are excluded from the main comparison.
