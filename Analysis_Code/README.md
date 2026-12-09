# Analysis Code

`analysis_pipeline.ipynb` reproduces the findings shown in the report. Each section of the notebook explains its method and summarises its findings; this README covers setup and running.

## Setup

Creating Virtual Environment (tested with Python 3.14.0)

```bash
cd Project_Code/Analysis_Code

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

Open `analysis_pipeline.ipynb`  and change the `RAW_DIR` in **Configuration** to the path where the raw data folder is kept (available upon request).  Then, all the cells can be run. 

Note: Blocks creating the motion pointclouds will take longer to run. This time can be reduced by increasing the `SUBSAMPLE` variable.

## Differences from the report

There are a few minor differences in the reproduced figures from the report none of which change the findings.
- **Movement variance across trials (4.6.2):** the report excluded right-arm segments for all participants. The notebook correctly excludes the left arm for left-handed participants, so this figure differs slightly from the report.



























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

## 
