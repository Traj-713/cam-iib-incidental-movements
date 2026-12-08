import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 16
plt.rcParams['ytick.labelsize'] = 16
# print(plt.rcParams.keys())
# sys.exit()
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['figure.titlesize'] = 20

# ============================================================
# Body-part column map
# ============================================================
BODY_PARTS = {
    "Pelvis":    [1, 2, 3, 4, 5, 6, 7],
    "Ab":        [8, 9, 10, 11, 12, 13, 14],
    "Chest":     [15, 16, 17, 18, 19, 20, 21],
    "Neck":      [22, 23, 24, 25, 26, 27, 28],
    "Head":      [29, 30, 31, 32, 33, 34, 35],
    "LShoulder": [36, 37, 38, 39, 40, 41, 42],
    "LUArm":     [43, 44, 45, 46, 47, 48, 49],
    "LFArm":     [50, 51, 52, 53, 54, 55, 56],
    "LHand":     [57, 58, 59, 60, 61, 62, 63],
    "RShoulder": [64, 65, 66, 67, 68, 69, 70],
    "RUArm":     [71, 72, 73, 74, 75, 76, 77],
    "RFArm":     [78, 79, 80, 81, 82, 83, 84],
    "RHand":     [85, 86, 87, 88, 89, 90, 91],
    "LThigh":    [92, 93, 94, 95, 96, 97, 98],
    "LShin":     [99, 100, 101, 102, 103, 104, 105],
    "LFoot":     [106, 107, 108, 109, 110, 111, 112],
    "RThigh":    [113, 114, 115, 116, 117, 118, 119],
    "RShin":     [120, 121, 122, 123, 124, 125, 126],
    "RFoot":     [127, 128, 129, 130, 131, 132, 133],
    # add "Screen": [145,146,147,148,149,150,151] if you want it included
}

EXCLUDED_BODYPARTS_R = ["RShoulder", "RUArm", "RFArm", "RHand"]
EXCLUDED_BODYPARTS_L = ["LShoulder", "LUArm", "LFArm", "LHand"]


def compute_trial_bodypart_variance(trial_data, body_parts=BODY_PARTS, handedness="R", ddof=0):
    """
    Parameters
    ----------
    trial_data : np.ndarray
        Shape (n_samples, n_features), e.g. trial["data"].
    body_parts : dict
        Maps body-part name -> list of column indices.
    ddof : int
        Variance ddof passed to np.var().

    Returns
    -------
    part_variance : dict
        body_part -> summed variance across its columns
    total_variance : float
        sum across all body parts
    """
    trial_data = np.asarray(trial_data)
    part_variance = {}
    for part_name, cols in body_parts.items():
        if handedness == "R" and part_name in EXCLUDED_BODYPARTS_R:
            continue
        elif handedness == "L" and part_name in EXCLUDED_BODYPARTS_L:
            continue
        part_block = trial_data[:, cols]              # shape (n_samples, 7)
        col_vars = np.var(part_block, axis=0, ddof=ddof)
        part_variance[part_name] = float(np.sum(col_vars))

    total_variance = float(np.sum(list(part_variance.values())))
    return part_variance, total_variance


# ============================================================
# Append variance metrics to each trial in your hierarchy dict
# ============================================================
def append_movement_variance_to_trials(hierarchy_dict, body_parts=BODY_PARTS, ddof=0):
    """
    Adds to each trial["metrics"]:
        - movement_variance_by_bodypart
        - movement_variance_total

    Also adds to the top-level dictionary:
        - movement_variance_trial_totals
        - movement_variance_mean_by_bodypart
        - movement_variance_total_all_trials
        - movement_variance_mean_total_per_trial
    """
    trials = hierarchy_dict.get("trials", [])
    trial_totals = []
    all_part_vals = defaultdict(list)

    for trial in trials:
        data = trial.get("data", None)
        if data is None or len(data) == 0:
            part_var = {k: np.nan for k in body_parts}
            total_var = np.nan
        else:
            handedness = hierarchy_dict["metadata"]["handedness"]
            part_var, total_var = compute_trial_bodypart_variance(
                data, body_parts=body_parts, ddof=ddof, handedness=handedness
            )

        if "metrics" not in trial or trial["metrics"] is None:
            trial["metrics"] = {}

        trial["metrics"]["movement_variance_by_bodypart"] = part_var
        trial["metrics"]["movement_variance_total"] = total_var

        trial_totals.append(total_var)
        for k, v in part_var.items():
            all_part_vals[k].append(v)

    hierarchy_dict["movement_variance_trial_totals"] = trial_totals
    hierarchy_dict["movement_variance_mean_by_bodypart"] = {
        k: float(np.nanmean(v)) for k, v in all_part_vals.items()
    }
    hierarchy_dict["movement_variance_total_all_trials"] = float(np.nansum(trial_totals))
    hierarchy_dict["movement_variance_mean_total_per_trial"] = float(np.nanmean(trial_totals))

    return hierarchy_dict





def plot_movement_variance_summary(
    participants,
    naive_participants,
    sus_participants,
    body_parts=None,
    show_participants=True,
    exclude_trials=None,
    figsize=(12, 6),
    save_path=None,
    sus=True,
    reFIT=False
):
    """
    Plot group-level movement variance summary across trials.

    Three series are plotted, each as scatter dots + linear regression line:
      - Baseline (all participants): trials 1-5 and {7,9,11,13,15}
      - Naive decoder (naive participants only): trials {6,8,10,12,14}
      - Suspicious decoder (sus=True only): trials {6,8,10,12,14}

    For each (participant, trial) cell: mean movement variance across selected
    body parts. The plotted point at each trial is the median of those per-
    participant means across the relevant group.

    Parameters
    ----------
    dataset : dict
        Top-level hierarchy keyed by participant ID (e.g. "P01", "P03_2").
    body_parts : list of str or None
        If None, all available body parts are used. If a list, only those
        parts are included; others are ignored.
    show_participants : bool
        If True, overlay faint per-participant dots for each series.
    exclude_trials : set/list or None
        Trial IDs to exclude.
    figsize : tuple
        Figure size.
    save_path : str or None
        If provided, save figure to this path.
    sus : bool
        If True, split decoder trials into naive vs suspicious series.
        If False, plot a single decoder series using all participants.
    """

    # ------------------------------------------------------------------
    # Trial sets
    # ------------------------------------------------------------------
    BASELINE_TRIALS = {1, 2, 3, 4, 5, 7, 9, 11, 13, 15}
    DECODER_TRIALS  = {6, 8, 10, 12, 14}

    for pid, p_dict in participants.items():
        append_movement_variance_to_trials(p_dict)

    if exclude_trials is None:
        exclude_trials = set()
    else:
        exclude_trials = set(exclude_trials)

    # ------------------------------------------------------------------
    # 1. Collect per-participant per-trial mean-of-body-parts
    # ------------------------------------------------------------------
    all_parts_seen = set()
    raw_data = {}

    for pid, p_dict in participants.items():
        trials = p_dict.get("trials", [])
        if not trials:
            continue

        p_trials = {}
        for i, trial in enumerate(trials):
            trial_id = trial.get("trial_id", i + 1)
            if trial_id in exclude_trials:
                continue

            metrics      = trial.get("metrics", {})
            by_part      = metrics.get("movement_variance_by_bodypart", None)
            stored_total = metrics.get("movement_variance_total", None)

            if by_part is not None:
                all_parts_seen.update(by_part.keys())

            if by_part is None and stored_total is None:
                continue

            p_trials[trial_id] = {
                "by_part":      by_part if by_part is not None else {},
                "stored_total": stored_total,
            }

        if p_trials:
            raw_data[pid] = p_trials

    if not raw_data:
        print(
            "No movement variance data found. "
            "Run append_movement_variance_to_trials() first."
        )
        return

    # ------------------------------------------------------------------
    # 2. Resolve body parts
    # ------------------------------------------------------------------
    if body_parts is None:
        selected_parts = sorted(all_parts_seen)
    else:
        selected_parts = [p for p in body_parts if p in all_parts_seen]
        missing = [p for p in body_parts if p not in all_parts_seen]
        if missing:
            print(f"Warning: body parts not found and skipped: {missing}")

    use_stored_total = not selected_parts

    # ------------------------------------------------------------------
    # 3. Build per-participant per-trial scalar (mean across body parts)
    # ------------------------------------------------------------------
    def _participant_trial_value(pid, trial_id):
        tdata = raw_data.get(pid, {}).get(trial_id, None)
        if tdata is None:
            return np.nan
        if use_stored_total:
            v = tdata.get("stored_total", np.nan)
            return float(v) if v is not None else np.nan
        by_part = tdata["by_part"]
        vals = [
            float(v) if (v := by_part.get(part, np.nan)) is not None else np.nan
            for part in selected_parts
        ]
        vals = np.array(vals, dtype=float)
        valid = vals[~np.isnan(vals)]
        return float(np.mean(valid)) if len(valid) > 0 else np.nan

    # ------------------------------------------------------------------
    # 4. Participant lists derived from filter functions (or all pids)
    # ------------------------------------------------------------------
    all_pids = list(raw_data.keys())

    if sus:
        naive_pids      = [p for p in all_pids if p in naive_participants]
        suspicious_pids = [p for p in all_pids if p in sus_participants]
    else:
        naive_pids      = all_pids  # single decoder series = everyone
        suspicious_pids = []

    # ------------------------------------------------------------------
    # 5. Group medians per trial
    # ------------------------------------------------------------------
    def _group_median_and_values(pids, trial_ids):
        trial_ids_sorted = sorted(trial_ids)
        mat = np.full((len(pids), len(trial_ids_sorted)), np.nan)
        for p_i, pid in enumerate(pids):
            for t_i, tid in enumerate(trial_ids_sorted):
                mat[p_i, t_i] = _participant_trial_value(pid, tid)
        medians = np.nanmedian(mat, axis=0)
        q25     = np.nanpercentile(mat, 25, axis=0)
        q75     = np.nanpercentile(mat, 75, axis=0)
        err_lo  = medians - q25   # downward bar length (median - Q25)
        err_hi  = q75 - medians   # upward bar length  (Q75 - median)
        return trial_ids_sorted, medians, mat, err_lo, err_hi

    bl_trials,    bl_med,    bl_mat,    bl_lo,    bl_hi    = _group_median_and_values(all_pids,        BASELINE_TRIALS)

    if sus:
        naive_trials, naive_med, naive_mat, naive_lo, naive_hi = _group_median_and_values(naive_pids,      DECODER_TRIALS)
        susp_trials,  susp_med,  susp_mat,  susp_lo,  susp_hi  = _group_median_and_values(suspicious_pids, DECODER_TRIALS)
    else:
        dec_trials,    dec_med,    dec_mat,    dec_lo,    dec_hi    = _group_median_and_values(all_pids,        DECODER_TRIALS)
    
    if reFIT:
        rf_trials,    rf_med,    rf_mat,    rf_lo,    rf_hi    = _group_median_and_values(all_pids,        [16])

    # ------------------------------------------------------------------
    # 6. Linear regression (fit in log10 space)
    # ------------------------------------------------------------------
    def _fit_line(x, y):
        mask = ~np.isnan(y)
        xv, yv = np.array(x)[mask], y[mask]
        if len(xv) < 2:
            return None
        result = stats.linregress(xv, np.log10(yv))
        r2 = result.rvalue ** 2
        return result.slope, result.intercept, r2, result.pvalue

    bl_reg    = _fit_line(bl_trials,    bl_med)
    naive_reg = _fit_line(naive_trials, naive_med)
    susp_reg  = _fit_line(susp_trials,  susp_med) if suspicious_pids else None

    # ------------------------------------------------------------------
    # 7. Plot
    # ------------------------------------------------------------------
    BLUE   = "steelblue"    # baseline
    ORANGE = "green"        # naive / all-decoder
    RED    = "darkviolet"   # suspicious decoder

    fig, ax = plt.subplots(figsize=figsize)

    # --- Grey shaded bands at decoder trials ---
    for tid in sorted(DECODER_TRIALS - exclude_trials):
        ax.axvspan(tid - 0.5, tid + 0.5, color="grey", alpha=0.15, zorder=0)

    # --- Per-participant faint dots ---
    if show_participants:
        for p_i in range(len(all_pids)):
            ax.scatter(bl_trials, bl_mat[p_i],
                       color=BLUE, alpha=0.25, s=35, zorder=1, linewidths=0)
        for p_i in range(len(naive_pids)):
            ax.scatter(naive_trials, naive_mat[p_i],
                       color=ORANGE, alpha=0.35, s=35, zorder=1, linewidths=0)
        if sus:
            for p_i in range(len(suspicious_pids)):
                ax.scatter(susp_trials, susp_mat[p_i],
                           color=RED, alpha=0.35, s=35, zorder=1, linewidths=0)

    # --- Regression lines + annotations ---
    def _p_str(p):
        """Format p-value as a tidy significance string."""
        if p < 0.001:
            return "p < .001"
        elif p < 0.01:
            return f"p = {p:.3f}"
        else:
            return f"p = {p:.3f}"

    def _draw_reg(reg, x_range, color, linestyle="-"):
        if reg is None:
            return
        slope, intercept, r2, pvalue = reg
        xs = np.linspace(min(x_range), max(x_range), 200)
        ys = 10 ** (slope * xs + intercept)
        ax.plot(xs, ys, color=color, linewidth=1.6, linestyle=linestyle,
                alpha=0.75, zorder=2)

    _draw_reg(bl_reg,    bl_trials,    BLUE)
    _draw_reg(naive_reg, naive_trials, ORANGE)
    if sus:
        _draw_reg(susp_reg, susp_trials, RED, linestyle="-")

    # --- Median dots + IQR error bars ---
    eb_kw = dict(fmt="none", capsize=6, capthick=1.5, linewidth=1.5, zorder=3)
    decoder_label = (
        f"Decoder — naive participants (n={len(naive_pids)})"
        if sus else
        f"Decoder — all participants (n={len(naive_pids)})"
    )
    ax.errorbar(bl_trials, bl_med,
                yerr=[bl_lo, bl_hi], color=BLUE, alpha=0.9, **eb_kw)
    ax.scatter(bl_trials, bl_med,
               color=BLUE, s=120, zorder=4,
               linewidths=1.5,
               label=f"Baseline — all participants (n={len(all_pids)})")
    if naive_pids:
        ax.errorbar(naive_trials, naive_med,
                    yerr=[naive_lo, naive_hi], color=ORANGE, alpha=0.9, **eb_kw)
        ax.scatter(naive_trials, naive_med,
                   color=ORANGE, s=120, zorder=4,
                   linewidths=1.5, marker="D", label=decoder_label)
    if sus and suspicious_pids:
        ax.errorbar(susp_trials, susp_med,
                    yerr=[susp_lo, susp_hi], color=RED, alpha=0.9, **eb_kw)
        ax.scatter(susp_trials, susp_med,
                   color=RED, s=120, zorder=4,
                   linewidths=1.5, marker="^",
                   label=f"Decoder — suspicious participants (n={len(suspicious_pids)})")

    # --- Axes ---
    all_trial_ids_sorted = sorted((BASELINE_TRIALS | DECODER_TRIALS) - exclude_trials)
    ax.set_xticks(all_trial_ids_sorted)
    ax.set_xticklabels([str(t) for t in all_trial_ids_sorted])
    ax.set_xlabel("Trial")
    ax.set_ylabel("Movement variance (log scale)")
    ax.set_yscale("log")

    parts_label = "all parts" if body_parts is None else ", ".join(body_parts)
    # ax.set_title(
    #     f"Median movement variance per trial  |  "
    #     f"body parts: {parts_label}  |  "
    #     f"regression in log space"
    # )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=16)

    # --- Stat boxes in figure space, below the legend ---
    # Build list of (label, color, reg) for active series only
    stat_series = [("Baseline", BLUE, bl_reg)]
    if naive_pids:
        naive_label = "Naive decoder" if sus else "Decoder"
        stat_series.append((naive_label, ORANGE, naive_reg))
    if sus and suspicious_pids:
        stat_series.append(("Sus. decoder", RED, susp_reg))

    n_boxes = len(stat_series)
    # Boxes sit in figure space: y just below the top-left legend area
    # Use figure.transFigure coords: x spans [0.01, 0.01 + n*box_w]
    box_w   = 0.08   # width of each box in figure fraction
    box_h   = 0.09   # height
    box_gap = 0.025
    x_start = 0.11   # left edge of first box (aligns with legend)
    y_bottom = 0.65  # figure fraction from bottom — sits just under legend

    for i, (label, color, reg) in enumerate(stat_series):
        x0 = x_start + i * (box_w + box_gap)
        # Draw a rounded box via FancyBboxPatch in figure coordinates
        from matplotlib.patches import FancyBboxPatch
        box = FancyBboxPatch(
            (x0, y_bottom), box_w, box_h,
            boxstyle="round,pad=0.01",
            transform=fig.transFigure,
            linewidth=1.0,
            edgecolor=color,
            facecolor="white",
            alpha=0.9,
            zorder=5,
            clip_on=False,
        )
        fig.add_artist(box)

        if reg is not None:
            _, _, r2, pvalue = reg
            r2_str = f"$R^2 = {r2:.2f}$"
            p_str  = _p_str(pvalue)
        else:
            r2_str = "$R^2 = $ —"
            p_str  = "p = —"

        # Series label (top of box)
        # R² (middle)
        fig.text(
            x0 + box_w / 2, y_bottom + box_h * 0.78,
            r2_str, color=color, fontsize=16,
            ha="center", va="center", transform=fig.transFigure,
            zorder=6, clip_on=False,
        )
        # p-value (bottom)
        fig.text(
            x0 + box_w / 2, y_bottom + box_h * 0.18,
            p_str, color=color, fontsize=16,
            ha="center", va="center", transform=fig.transFigure,
            zorder=6, clip_on=False,
        )

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

