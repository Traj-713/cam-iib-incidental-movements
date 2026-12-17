"""
Quantifies the pelvis-centric point clouds, per participant and trial.

    spread : median distance from the trial's median posture (mm)
             -> how far people move, i.e. the size of the cloud
    speed  : distance travelled per second (mm/s)
             -> how much people move, whatever the size of the cloud

Both are averaged over the upper-body segments, without the dominant arm.
The participant is the unit of replication.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
from scipy import stats
from scipy.signal import butter, sosfiltfilt

from .group_stats import DECODER_IDS, BASELINE_IDS, GROUPS, COLOURS, _mixed_anova

# Same order as skeleton_trajectory_viewer.py
BODY_PARTS = ["Pelvis", "Ab", "Chest", "Neck", "Head",
              "LShoulder", "LUArm", "LFArm", "LHand",
              "RShoulder", "RUArm", "RFArm", "RHand",
              "LThigh", "LShin", "LFoot", "RThigh", "RShin", "RFoot"]
TRUNK = ["Ab", "Chest", "Neck", "Head"]
ARM   = ["Shoulder", "UArm", "FArm", "Hand"]

TRAINING_IDS = [1, 2, 3, 4, 5]
MEASURES     = {"spread": "Spread from median posture (mm)",
                "speed":  "Distance moved per second (mm/s)"}
BASELINE_COLOUR = "steelblue"


def pelvis_centric_positions(data, segments):
    """(n_samples, n_segments, 3) positions relative to the pelvis, plus the rows kept."""
    skel = np.asarray(data)[:, 1:1 + 7 * len(BODY_PARTS)].astype(float)
    skel = skel.reshape(len(skel), len(BODY_PARTS), 7)
    idx  = [BODY_PARTS.index(s) for s in segments]
    q, p0, p = skel[:, 0, :4], skel[:, 0, 4:], skel[:, idx, 4:]

    norm = np.linalg.norm(q, axis=1)
    keep = np.isfinite(norm) & (norm > 0) & np.isfinite(p0).all(1) & np.isfinite(p).all((1, 2))
    q, rel = q[keep] / norm[keep][:, None], (p - p0[:, None])[keep]

    # Rotate by the inverse pelvis orientation; quaternions are (x, y, z, w)
    v, w = -q[:, None, :3], q[:, None, 3:]
    t    = 2 * np.cross(v, rel)
    return rel + w * t + np.cross(v, t), keep


def trial_movement(trial, handedness, cutoff_hz=6.0, units_to_mm=1000.0):
    """Returns (spread in mm, speed in mm/s) for one trial."""
    data = trial.get("data")
    if data is None or len(data) < 50:
        return np.nan, np.nan
    side      = {"R": "L", "L": "R"}[str(handedness).upper()]     # non-dominant arm
    pos, keep = pelvis_centric_positions(data, TRUNK + [side + a for a in ARM])
    time      = np.asarray(data)[keep, 0].astype(float)
    if len(pos) < 50:
        return np.nan, np.nan
    pos = pos * units_to_mm

    spread = np.median(np.linalg.norm(pos - np.median(pos, axis=0), axis=-1), axis=0).mean()

    # Low-pass first: sensor jitter would otherwise add up as distance moved
    dt    = np.diff(time)
    step  = np.median(dt[dt > 0])
    sos   = butter(4, cutoff_hz, fs=1 / step, output="sos")
    moved = np.linalg.norm(np.diff(sosfiltfilt(sos, pos, axis=0), axis=0), axis=-1).mean(axis=1)
    ok    = (dt >= 0) & (dt < 5 * step)                           # ignore gaps in recording
    return spread, moved[ok].sum() / dt[ok].sum()


def movement_table(naive_data, suspicious_data, **kwargs):
    """One row per participant x trial, with columns spread and speed."""
    shared = set(naive_data) & set(suspicious_data)
    if shared:
        raise ValueError(f"Participants in both groups: {sorted(shared)}")
    wanted, rows = set(TRAINING_IDS + BASELINE_IDS + DECODER_IDS), []
    for group, people in zip(GROUPS, (naive_data, suspicious_data)):
        for pid, p in people.items():
            for trial in p["trials"]:
                if trial["trial_id"] in wanted:
                    spread, speed = trial_movement(trial, p["metadata"]["handedness"], **kwargs)
                    rows.append(dict(pid=pid, group=group, trial_id=trial["trial_id"],
                                     condition="decoder" if trial["trial_id"] in DECODER_IDS else "baseline",
                                     spread=spread, speed=speed))
    return pd.DataFrame(rows)


def movement_stats(table):
    """
    Tests on log10(decoder / following baseline trial).
    Returns (summary and group tests, ANOVA table).
    """
    summary, anovas = [], []
    for m in MEASURES:
        wide  = table.pivot(index=["group", "pid"], columns="trial_id", values=m)
        ratio = pd.DataFrame(np.log10(wide[DECODER_IDS].to_numpy() / wide[BASELINE_IDS].to_numpy()),
                             index=wide.index, columns=range(1, 6))
        base, dec = wide[BASELINE_IDS].median(axis=1), wide[DECODER_IDS].median(axis=1)
        person    = ratio.mean(axis=1).dropna()
        naive, sus = person["naive"], person["suspicious"]
        p_cond    = stats.wilcoxon(person).pvalue
        U, p_grp  = stats.mannwhitneyu(naive, sus, alternative="two-sided")

        fmt = lambda s: "{:.1f} [{:.1f}, {:.1f}]".format(*np.nanpercentile(s, [50, 25, 75]))
        for label, b, d, r in [("everyone", base, dec, person),
                               ("naive", base["naive"], dec["naive"], naive),
                               ("suspicious", base["suspicious"], dec["suspicious"], sus)]:
            summary.append(dict(measure=m, group=label, n=len(r), baseline=fmt(b),
                                decoder=fmt(d), ratio=round(10 ** r.median(), 2)))
        print(f"\n{MEASURES[m]}")
        print(pd.DataFrame(summary[-3:]).drop(columns="measure").to_string(index=False))
        print(f"  decoder vs baseline (Wilcoxon):       p = {p_cond:.4f}")
        print(f"  naive vs suspicious (Mann-Whitney):   U = {U:.1f}, p = {p_grp:.4f}, "
              f"effect size = {1 - 2 * U / (len(naive) * len(sus)):.2f}")

        long = ratio.rename_axis(columns="trial").stack().rename(m).reset_index()
        anovas.append(_mixed_anova(long, m)[0])

    anova = pd.concat(anovas, ignore_index=True)
    print("\nMixed ANOVA on log10(decoder / baseline), Greenhouse-Geisser corrected")
    print(anova.round(4).to_string(index=False))
    return pd.DataFrame(summary), anova


def plot_movement(table, measure="spread", savepath=None, figsize=(12, 6)):
    """Median and IQR across participants for each trial; faint dots are individuals."""
    fig, ax = plt.subplots(figsize=figsize)
    for tid in DECODER_IDS:
        ax.axvspan(tid - 0.5, tid + 0.5, color="grey", alpha=0.15, zorder=0)

    series = [("Baseline, everyone", BASELINE_COLOUR, "o", 0.0,
               table[table["condition"] == "baseline"])]
    for g, marker, off in zip(GROUPS, ("D", "^"), (-0.15, 0.15)):
        series.append((f"Decoder, {g}", COLOURS[g], marker, off,
                       table[(table["condition"] == "decoder") & (table["group"] == g)]))

    for label, colour, marker, off, d in series:
        ax.scatter(d["trial_id"] + off, d[measure], color=colour, alpha=0.3, s=30,
                   linewidths=0, zorder=1)
        q = d.groupby("trial_id")[measure].quantile([0.25, 0.5, 0.75]).unstack()
        ax.errorbar(q.index + off, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]],
                    fmt=marker, color=colour, markersize=10, capsize=5, capthick=1.5,
                    elinewidth=1.5, zorder=3, label=f"{label} (n={d['pid'].nunique()})")

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(sorted(table["trial_id"].unique()))
    ax.set_xlabel("Trial")
    ax.set_ylabel(MEASURES[measure])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.show()
    return fig, ax


def plot_movement_comparisons(table, measure="spread", by_trial=False, savepath=None,
                              figsize=(11, 10)):
    """
    Four graphs on one shared log axis:
        naive: baseline vs decoder        | suspicious: baseline vs decoder
        baseline: naive vs suspicious     | decoder: naive vs suspicious

    by_trial=False : one dot per participant (median of their 5 trials), bar = group
                     median. Top row is paired (Wilcoxon), bottom row is not (Mann-Whitney).
    by_trial=True  : group median and IQR for each of the 5 trial pairs, without tests.
    Uses baseline trials 7, 9, 11, 13, 15. Values are raw, not baseline-corrected.
    Returns a table of the tests (uncorrected p), or None if by_trial=True.
    """
    d = table[table["trial_id"].isin(DECODER_IDS + BASELINE_IDS)].copy()
    d["pair"] = d["trial_id"].map({t: i for ids in (DECODER_IDS, BASELINE_IDS)
                                   for i, t in enumerate(ids, start=1)})
    person = d.groupby(["group", "pid", "condition"])[measure].median().unstack("condition").dropna()

    # (title, [(tick label, group, condition, colour), ...], paired)
    base = lambda g, label, c: (label, g, "baseline", c)
    dec  = lambda g, label: (label, g, "decoder", COLOURS[g])
    panels = [
        ("Naive",      [base("naive", "Baseline", BASELINE_COLOUR), dec("naive", "Decoder")], True),
        ("Suspicious", [base("suspicious", "Baseline", BASELINE_COLOUR), dec("suspicious", "Decoder")], True),
        ("Baseline",   [base(g, g.capitalize(), COLOURS[g]) for g in GROUPS], False),
        ("Decoder",    [dec(g, g.capitalize()) for g in GROUPS], False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharey=True)
    tests = []
    for ax, (title, sides, paired) in zip(axes.flat, panels):
        if by_trial:
            for k, (label, g, cond, colour) in enumerate(sides):
                s   = d[(d["group"] == g) & (d["condition"] == cond)]
                off = (k - 0.5) * 0.16
                ax.scatter(s["pair"] + off, s[measure], color=colour, alpha=0.3, s=25, linewidths=0)
                q = s.groupby("pair")[measure].quantile([0.25, 0.5, 0.75]).unstack()
                ax.errorbar(q.index + off, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]],
                            color=colour, marker="o", markersize=8, lw=2, capsize=4,
                            label=f"{label} (n={s['pid'].nunique()})")
            ax.set_xticks(range(1, 6))
            ax.set_xlabel("Trial pair")
            ax.legend(loc="upper left")
            ax.set_title(title)
        else:
            vals = [person.loc[g, cond] for _, g, cond, _ in sides]
            if paired:
                ax.plot([0, 1], np.array([vals[0], vals[1]]), color="grey", lw=1, alpha=0.5, zorder=1)
                p, name = stats.wilcoxon(np.log10(vals[1] / vals[0])).pvalue, "Wilcoxon"
            else:
                p, name = stats.mannwhitneyu(*vals, alternative="two-sided").pvalue, "Mann-Whitney"
            for x, (v, (_, _, _, colour)) in enumerate(zip(vals, sides)):
                jitter = 0 if paired else np.linspace(-0.12, 0.12, len(v))
                ax.scatter(x + jitter * np.ones(len(v)), v, color=colour, s=55, alpha=0.75,
                           linewidths=0, zorder=2)
                ax.hlines(v.median(), x - 0.22, x + 0.22, color=colour, lw=3.5, zorder=3)
            ax.set_xticks([0, 1], [f"{s[0]}\n(n={len(v)})" for s, v in zip(sides, vals)])
            ax.set_xlim(-0.5, 1.5)
            p_str = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            ax.set_title(f"{title}\n{name}, {p_str}")
            tests.append(dict(graph=title, comparison=f"{sides[0][0]} vs {sides[1][0]}", test=name,
                              median_1=vals[0].median(), median_2=vals[1].median(), p=p))
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, axis="y", alpha=0.25)
    for ax in axes[:, 0]:
        ax.set_ylabel(MEASURES[measure])
        ax.set_ylim((0.5,120))
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.show()
    if by_trial:
        return None
    tests = pd.DataFrame(tests)
    print(f"{MEASURES[measure]}, uncorrected p")
    print(tests.round(4).to_string(index=False))
    return tests