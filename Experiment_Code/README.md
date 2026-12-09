# Experiment Code

Runs the cursor-control experiment: streams live motion capture from OptiTrack, runs the pygame task, trains the per-participant decoder and records each session. For the project overview, see the [top-level README](../README.md).

## Requirements

**Hardware**
- OptiTrack motion capture system running Motive
- [DISPLAY / COMPUTER SPEC IF RELEVANT]

**Software**
- Python 3.14 [CHECK: why 3.14 is required, e.g. a specific library]
- Motive [VERSION], with [STREAMING SETTINGS, e.g. NatNet, skeleton asset name]

## Setup

```bash
cd Project_Code/Experiment_Code

python3.14 -m venv .venv             # Windows: py -3.14 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set up OptiTrack and Motive as described in [OPTITRACK_SETUP.md](OPTITRACK_SETUP.md) before running a session.

## Running a session

[COMMAND TO START, e.g. `python main.py`]

Session structure:
1. 5 practice trials (not recorded)
2. Short break
3. Trials 1-5: baseline, used to train the decoder
4. Trials 6-15: alternating decoder (6, 8, 10, 12, 14) and baseline (7, 9, 11, 13, 15)
5. Trial 16: ReFIT

[HOW THE OPERATOR ENTERS PARTICIPANT ID, HANDEDNESS, SESSION; WHAT TO TELL PARTICIPANTS]

## Key parameters

| Parameter | Value |
|---|---|
| Decoder | Ridge regression, α = 10 |
| Decoder training data | 5 baseline trials |
| Decoder inputs | Torso, head and non-dominant arm (dominant arm and lower limbs excluded) |
| Input noise σ | 0.05 |
| Output smoothing | Exponential, α = 0.7 |
| Combined latency | 15.76 ms |
| Motion capture rate | 120 Hz |
| Arena / cursor / target radius | 550 / 20 / 60 px |

[WHERE THESE ARE SET IN THE CODE]

## Output

Each session is saved as one folder named `P##_<handedness><session><flags>_<timestamp>` in [OUTPUT LOCATION].

[FILES INSIDE EACH FOLDER AND WHAT THEY CONTAIN; MEANING OF EACH FLAG]

To analyse a session, place its folder in the raw data directory used by `Analysis_Code` (`RAW_DIR`).
