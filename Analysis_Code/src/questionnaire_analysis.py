import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from scipy import stats
from scipy.stats import mannwhitneyu


plt.rcParams['axes.labelsize']  = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['axes.titlesize']  = 20
plt.rcParams['legend.fontsize'] = 20





def plot_questionnaire_ratings(savepath=None):

    task_baseline  = np.array([1,6,0,1,3,0,1,1,1,2,1,1,1,1,0])
    task_decoder   = np.array([9,8,9,7,9,8,10,9,8,9,10,8,9,8,8])
    ctrl_baseline  = np.array([10,8,10,9,9,10,9,10,10,9,10,9,9,9,10])
    ctrl_decoder   = np.array([2,3,2,4,1,2,1,7,2,2,0,3,1,2,4])
    print("Standard Deviations:")
    print(f"Task difficulty baseline {np.std(task_baseline)}")
    print(f"Task difficulty baseline {np.std(task_decoder)}")
    print(f"Control difficulty baseline {np.std(ctrl_baseline)}")
    print(f"Control difficulty baseline {np.std(ctrl_decoder)}")

    # outlier participant indices (0-indexed)
    green_idx   = 12   # decoder controllability outlier (7)
    magenta_idx = 3   # decoder task difficulty outlier (7)

    means = [task_baseline.mean(), task_decoder.mean(),
             ctrl_baseline.mean(), ctrl_decoder.mean()]
    stds  = [task_baseline.std(),  task_decoder.std(),
             ctrl_baseline.std(),  ctrl_decoder.std()]
    data  = [task_baseline, task_decoder, ctrl_baseline, ctrl_decoder]

    x      = np.array([0, 0.4, 1.0, 1.4])
    colors = ['steelblue', 'darkorange', 'steelblue', 'darkorange']

    # per-bar point colours: default, then override for outlier participants
    def point_colors(arr, bar_idx):
        base = colors[bar_idx]
        c = [base] * len(arr)
        c[green_idx]   = 'limegreen'
        c[magenta_idx] = 'magenta'
        return c

    np.random.seed(42)
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x, means, width=0.35, color=colors, alpha=0.6, yerr=stds,
           capsize=5, error_kw=dict(linewidth=1.5, ecolor='black'))

    for bar_idx, (xi, d) in enumerate(zip(x, data)):
            jitter = np.random.uniform(-0.08, 0.08, size=len(d))
            pc = point_colors(d, bar_idx)
            for j, (xj, yj, c) in enumerate(zip(xi + jitter, d, pc)):
                is_outlier = c in ('limegreen', 'magenta')
                ax.scatter(xj, yj, color=c,
                        edgecolors='black',
                        linewidths=1.0 if is_outlier else 0.5,
                        zorder=5 if is_outlier else 3,
                        s=50 if is_outlier else 30,
                        alpha=1.0)

    ax.set_xticks([0.2, 1.2])
    ax.set_xticklabels(['Task Difficulty', 'Cursor Controllability'])
    ax.set_ylabel('Mean Rating (0–10)')
    ax.set_ylim(0, 12)
    ax.set_yticks(range(0, 11))

    baseline_patch  = mpatches.Patch(color='steelblue',  label='Baseline')
    decoder_patch   = mpatches.Patch(color='darkorange', label='Decoder')
    green_patch     = mpatches.Patch(color='limegreen',  label='P13')
    magenta_patch   = mpatches.Patch(color='magenta',    label='P04')
    ax.legend(handles=[baseline_patch, decoder_patch, green_patch, magenta_patch], loc="upper right", ncol=4, bbox_to_anchor=(1.0, 1.02))

    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
    plt.show()

DECODER_TRIAL_IDS = {6, 8, 10, 12, 14}


# =============================================================================
# EXTRACTION
# =============================================================================

def extract_fatigue_metrics(master_data, fatigue):
    """
    Extract median accumulated error and stuck proportion for each participant
    in the fatigue dict, across all decoder trials.

    Parameters
    ----------
    master_data : dict
        Master hierarchy keyed by participant ID.
    fatigue : dict
        Mapping of participant ID -> fatigue score, e.g. {"P01": 5, "P07": 4}.

    Returns
    -------
    dict
        Keyed by participant ID, each value is:
            {
                'fatigue'                   : int,
                'median_accumulated_error'  : float,   # px
                'stuck_proportion'          : float,   # [0, 1]
            }
        Participants missing from master_data are skipped with a warning.
    """
    results = {}

    for pid, fatigue_score in fatigue.items():
        if pid not in master_data:
            print(f"[WARNING] {pid} not found in master_data — skipping.")
            continue

        participant = master_data[pid]
        accumulated_errors = []
        n_total  = 0
        n_stuck  = 0

        for trial in participant["trials"]:
            if trial["trial_id"] not in DECODER_TRIAL_IDS:
                continue

            for target in trial["targets"]:
                acc_err = target["metrics"].get("accumulated_error", np.nan)
                stuck   = target["flags"].get("stuck", False)

                if not np.isnan(acc_err):
                    accumulated_errors.append(acc_err)

                n_total += 1
                if stuck:
                    n_stuck += 1

        median_acc_err   = np.median(accumulated_errors) if accumulated_errors else np.nan
        stuck_proportion = n_stuck / n_total             if n_total > 0        else np.nan

        results[pid] = {
            "fatigue"                  : fatigue_score,
            "median_accumulated_error" : median_acc_err,
            "stuck_proportion"         : stuck_proportion,
        }

    return results


# =============================================================================
# PLOTTING
# =============================================================================

def plot_fatigue_metrics(metrics_data, outliers=None, savepath=None):
    """
    Plot median accumulated error and stuck proportion against fatigue score,
    with participant labels, optional outlier highlighting, and linear regression.

    Parameters
    ----------
    metrics_data : dict
        Output of extract_fatigue_metrics().
    outliers : list of str, optional
        Participant IDs to flag as outliers (e.g. ["P01", "P07"]).
        If provided, two regression lines are drawn (all points vs. excluding
        outliers) and outlier points are rendered in a distinct colour.
        If None, a single regression line is drawn.
    """
    outliers = set(outliers) if outliers else set()

    pids      = list(metrics_data.keys())
    fatigue   = np.array([metrics_data[p]["fatigue"]                   for p in pids], dtype=float)
    acc_err   = np.array([metrics_data[p]["median_accumulated_error"]  for p in pids], dtype=float)
    stuck_pr  = np.array([metrics_data[p]["stuck_proportion"]          for p in pids], dtype=float)

    is_outlier = np.array([p in outliers for p in pids])

    # ── colours ──────────────────────────────────────────────────────────────
    C_MAIN    = "#2E86AB"   # blue  — normal points
    C_OUT     = "#E84855"   # red   — outlier points
    C_REG_ALL = "#555555"   # dark grey — regression (all)
    C_REG_IN  = "#2E86AB"   # blue  — regression (excl. outliers)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # fig.suptitle("Decoder Performance vs. Reported Fatigue", fontsize=13, fontweight="bold", y=1.01)

    metrics = [
        (acc_err,  "Median Accumulated Error (px)",  "Median Accumulated Error"),
        (stuck_pr, "Stuck Proportion",               "Stuck Proportion"),
    ]

    for ax, (y_vals, ylabel, title) in zip(axes, metrics):

        # ── valid mask (drop NaNs) ────────────────────────────────────────
        valid       = ~np.isnan(y_vals)
        x_all       = fatigue[valid]
        y_all       = y_vals[valid]
        out_mask    = is_outlier[valid]
        pids_valid  = [p for p, v in zip(pids, valid) if v]

        # ── scatter ───────────────────────────────────────────────────────
        texts = []
        for i, (xi, yi, pid) in enumerate(zip(x_all, y_all, pids_valid)):
            is_out  = pid in outliers
            colour  = C_OUT if is_out else C_MAIN
            marker  = "D"   if is_out else "o"
            zorder  = 4     if is_out else 3

            ax.scatter(xi, yi, color=colour, marker=marker,
                       s=70, zorder=zorder, edgecolors="white", linewidths=0.6)
            
            # texts.append(ax.text(xi, yi, pid, fontsize=14, color='k', zorder=5))

            # label every point
            ax.annotate(
                pid,
                xy=(xi, yi),
                xytext=(-10, -15),
                textcoords="offset points",
                fontsize=13,
                color='k',
                zorder=5,
                # path_effects=[pe.withStroke(linewidth=2, foreground="white")],
            )


            # adjust_text(
            #     texts,
            #     ax=ax,
            #     # arrowprops=dict(arrowstyle="-", color="grey", lw=0.7),
            #     expand=(1.2, 1.2),
            #     force_text=(0.2, 0.2),
            # )

        # ── regression helpers ────────────────────────────────────────────
        def _reg_line(x, y, colour, label, linestyle="-"):
            if len(x) < 2:
                return
            slope, intercept, r, p, _ = stats.linregress(x, y)
            x_fit = np.linspace(x.min(), x.max(), 200)
            y_fit = slope * x_fit + intercept
            sign  = "+" if intercept >= 0 else "-"
            # eq    = f"y = {slope:.3f}x {sign} {abs(intercept):.1f}  (r={r:.2f}, p={p:.3f})"
            eq    = f"(R²={r**2:.2f}, p={p:.3f})"

            ax.plot(x_fit, y_fit, color=colour, linestyle=linestyle,
                    linewidth=1.8, label=f"{label}\n{eq}", zorder=2)

        if outliers:
            # all points
            _reg_line(x_all, y_all, C_REG_ALL, "All participants", linestyle="--")
            # excluding outliers
            x_in = x_all[~out_mask]
            y_in = y_all[~out_mask]
            _reg_line(x_in, y_in, C_REG_IN, "Excl. outliers", linestyle="-")
        else:
            _reg_line(x_all, y_all, C_REG_ALL, "Linear fit")

        # ── legend for outlier markers ────────────────────────────────────
        if outliers and out_mask.any():
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor=C_MAIN,
                       markersize=8, label="Normal"),
                Line2D([0], [0], marker="D", color="w", markerfacecolor=C_OUT,
                       markersize=8, label="Outlier"),
            ]
            ax.legend(handles=legend_elements, loc="best", fontsize=16,
                      framealpha=0.85, title="Participants", title_fontsize=16)

            # regression legend separate (below)
            reg_handles, reg_labels = ax.get_legend_handles_labels()
            reg_leg = ax.legend(reg_handles, reg_labels, loc="best",
                                fontsize=16, framealpha=0.85)
            ax.add_artist(reg_leg if outliers and out_mask.any() else ax.get_legend())

        else:
            ax.legend(loc="best", fontsize=16, framealpha=0.85)

        # ── aesthetics ────────────────────────────────────────────────────
        ax.set_xlabel("Fatigue Score", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        # ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=16)

    plt.tight_layout()
    if savepath:
        fig.savefig(f"{savepath}", dpi=300, bbox_inches="tight")
    plt.show()





def test_questionnaire_group_differences():
    

    task_baseline = np.array([1,6,0,1,3,0,1,1,1,2,1,1,1,1,0])
    task_decoder  = np.array([9,8,9,7,9,8,10,9,8,9,10,8,9,8,8])
    ctrl_baseline = np.array([10,8,10,9,9,10,9,10,10,9,10,9,9,9,10])
    ctrl_decoder  = np.array([2,3,2,4,1,2,1,7,2,2,0,3,1,2,4])

    suspicious = np.array([0,1,1,0,1,0,1,1,0,0,1,1,1,0,1], dtype=bool)
    naive      = ~suspicious

    groups = {
        "Task Difficulty — Baseline":          task_baseline,
        "Task Difficulty — Decoder":           task_decoder,
        "Cursor Controllability — Baseline":   ctrl_baseline,
        "Cursor Controllability — Decoder":    ctrl_decoder,
    }

    print("=" * 60)
    print("Mann-Whitney U: Naive vs Suspicious")
    print("=" * 60)

    for name, data in groups.items():
        naive_vals = data[naive]
        sus_vals   = data[suspicious]
        u_stat, p  = mannwhitneyu(naive_vals, sus_vals, alternative='two-sided')

        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

        print(f"\n{name}")
        print(f"  Naive      : n={len(naive_vals)}, median={np.median(naive_vals):.1f}, "
              f"IQR=[{np.percentile(naive_vals,25):.1f}, {np.percentile(naive_vals,75):.1f}]")
        print(f"  Suspicious : n={len(sus_vals)}, median={np.median(sus_vals):.1f}, "
              f"IQR=[{np.percentile(sus_vals,25):.1f}, {np.percentile(sus_vals,75):.1f}]")
        print(f"  U={u_stat:.1f}, p={p:.4f} {sig}")

    print("\n" + "=" * 60)
    print("Significance: * p<0.05  ** p<0.01  *** p<0.001  ns=not significant")
    print("=" * 60)
