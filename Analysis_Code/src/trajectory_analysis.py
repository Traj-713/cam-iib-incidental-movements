import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from typing import Dict, List, Tuple
import pwlf
from scipy.stats import mannwhitneyu
from scipy.stats import wilcoxon
from scipy import stats

plt.rcParams['axes.labelsize']  = 22
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['axes.titlesize']  = 20
plt.rcParams['legend.fontsize'] = 20


ANALYSIS_BASELINE_TRIALS = [7,9,11,13,15]

BASELINE_TRIAL_IDS = {1, 2, 3, 4, 5, 7, 9, 11, 13, 15}
DECODER_TRIAL_IDS  = {6, 8, 10, 12, 14}


# =============================================================================
# Shared helpers
# =============================================================================

def _collect_distance_traces(trials, target_key="targets", skip_stuck=False,
                              pad=True, pad_to=600):
    """
    Walk a list of trials and return (all_t, all_dist, acq_times, n_targets).

    pad=True  : LOCF-pad each trace to pad_to samples (5 s at 120 Hz)
    pad=False : return raw traces as recorded (dropout artefacts possible)
    """
    all_t, all_dist, acq_times = [], [], []
    n_targets = 0

    for trial in trials:
        for targ in trial.get(target_key, []):
            n_targets += 1
            if skip_stuck and targ["flags"].get("stuck") is True:
                continue

            trace = targ.get("distance_trace", {})
            t_rel = np.asarray(trace.get("t_rel", []))
            dist  = np.asarray(trace.get("distance", []))
            if len(dist) == 0:
                continue

            if pad:
                if len(dist) < pad_to:
                    pad_length = pad_to - len(dist)
                    dt    = np.mean(np.diff(t_rel)) if len(t_rel) > 1 else (1 / 120)
                    t_ext = t_rel[-1] + dt * np.arange(1, pad_length + 1)
                    dist  = np.concatenate([dist,  np.full(pad_length, dist[-1])])
                    t_rel = np.concatenate([t_rel, t_ext])
                else:
                    dist  = dist[:pad_to]
                    t_rel = t_rel[:pad_to]

            all_t.append(t_rel)
            all_dist.append(dist)

            if targ.get("popped", True):
                t_val = targ.get("metrics", {}).get("max_time_alive")
                if t_val is not None:
                    acq_times.append(t_val)

    return all_t, all_dist, acq_times, n_targets


def _group_trials_by_control(trials):
    """Split a list of trials into baseline / decoder / refit groups."""
    groups = {"baseline": [], "decoder": [], "refit": []}
    for tr in trials:
        label = tr.get("control_label", "").lower()
        if label in groups:
            groups[label].append(tr)
    return groups


def _compute_summary(all_t, all_dist, use_median=True):
    """
    Compute a population summary trace.
    Returns (summary_t, summary_dist, p10, p90), or (None, None, None, None).
    """
    if len(all_dist) == 0:
        return None, None, None, None

    max_len  = max(len(x) for x in all_dist)
    dist_mat = np.full((len(all_dist), max_len), np.nan)
    t_mat    = np.full((len(all_t),    max_len), np.nan)

    for i, (t_rel, dist) in enumerate(zip(all_t, all_dist)):
        dist_mat[i, :len(dist)]  = dist
        t_mat[i,    :len(t_rel)] = t_rel

    summary_t    = np.nanmean(t_mat, axis=0)
    summary_dist = (np.nanmedian(dist_mat, axis=0) if use_median
                    else np.nanmean(dist_mat, axis=0))
    p10 = np.nanpercentile(dist_mat, 10, axis=0)
    p90 = np.nanpercentile(dist_mat, 90, axis=0)

    return summary_t, summary_dist, p10, p90


def _collect_condition(master_data, condition, target_key="targets", pad=True, skip_stuck=False):
    """
    Collect all traces for one condition across all participants in master_data.
    Returns (all_t, all_dist, acq_times, n_targets).
    """
    all_t, all_dist, acq_times, n_targets = [], [], [], 0
    for p in master_data.values():
        tg = _group_trials_by_control(p.get("trials", []))
        t, d, aq, nt = _collect_distance_traces(tg[condition], target_key, pad=pad, skip_stuck=skip_stuck)
        all_t.extend(t);  all_dist.extend(d)
        acq_times.extend(aq); n_targets += nt
    return all_t, all_dist, acq_times, n_targets

# =============================================================================
# Overlay helpers
# =============================================================================

def fit_piecewise_linear(
    t: np.ndarray,
    distance: np.ndarray,
    smooth_window: float = 0.2,
    margin_fraction: float = 0.2,
    d_final_window: float = 0.5,
    fs: float = 120.0,
) -> Dict:
    """
    Fit a three-phase piecewise linear model to a median distance trace.

    Phases
    ------
    1 — slow early movement  (shallow negative slope)
    2 — main approach        (steeper negative slope)
    3 — asymptote            (nearly flat)

    Changepoints are detected by thresholding on distance:
        cp1 — first time distance drops below  d0      - margin
        cp2 — first time distance drops below  d_final + margin
    where margin = margin_fraction * (d0 - d_final)

    Parameters
    ----------
    smooth_window    : uniform filter width for smoothing (s)
    margin_fraction  : fraction of total descent used as symmetric margin
    d_final_window   : seconds at end of trace used to estimate d_final
    fs               : nominal sampling rate (Hz)
    """
    smooth_samples = max(3, int(smooth_window * fs))
    smoothed       = uniform_filter1d(distance.astype(float), size=smooth_samples)
    dt             = np.mean(np.diff(t))
    derivative     = np.gradient(smoothed, dt)
    deriv_smooth   = uniform_filter1d(derivative, size=smooth_samples)

    # ── Distance-based changepoint detection ──────────────────────────────────
    d0      = float(smoothed[0])
    n_final = max(1, int(d_final_window * fs))
    d_final = float(np.mean(smoothed[-n_final:]))
    margin  = margin_fraction * (d0 - d_final)

    cp1_thresh = d0      - margin
    cp2_thresh = d_final + margin

    below_cp1 = np.where(smoothed < cp1_thresh)[0]
    cp1_idx   = int(below_cp1[0]) if len(below_cp1) > 0 else len(t) // 3

    # cp2 must come after cp1
    below_cp2 = np.where(
        (smoothed < cp2_thresh) & (np.arange(len(smoothed)) > cp1_idx)
    )[0]
    cp2_idx = int(below_cp2[0]) if len(below_cp2) > 0 else 2 * len(t) // 3

    cp1 = float(t[cp1_idx])
    cp2 = float(t[cp2_idx])

    # ── Fit linear segments ───────────────────────────────────────────────────
    def _fit_segment(t_seg, d_seg):
        if len(t_seg) < 2:
            return np.nan, t_seg, np.full_like(t_seg, np.nan)
        slope, intercept = np.polyfit(t_seg, d_seg, 1)
        return float(slope), t_seg, slope * t_seg + intercept

    idx1 = np.arange(0,       cp1_idx + 1)
    idx2 = np.arange(cp1_idx, cp2_idx + 1)
    idx3 = np.arange(cp2_idx, len(t))

    slope1, t1, y1 = _fit_segment(t[idx1], smoothed[idx1])
    slope2, t2, y2 = _fit_segment(t[idx2], smoothed[idx2])
    slope3, t3, y3 = _fit_segment(t[idx3], smoothed[idx3])

    return {
        "cp1": cp1, "cp2": cp2,
        "cp1_idx": cp1_idx, "cp2_idx": cp2_idx,
        "d0": d0, "d_final": d_final, "margin": margin,
        "phase1_slope": slope1, "phase2_slope": slope2, "phase3_slope": slope3,
        "phase1_fit": (t1, y1), "phase2_fit": (t2, y2), "phase3_fit": (t3, y3),
        "smoothed_dist":       smoothed,
        "smoothed_derivative": deriv_smooth,
    }


def fit_piecewise_linear_segmented(
    t: np.ndarray,
    distance: np.ndarray,
    smooth_window: float = 0.2,
    fs: float = 120.0,
) -> Dict:
    """
    Fit a three-phase piecewise linear model using segmented regression (pwlf).
    Breakpoints are optimised to minimise residuals rather than threshold-detected.

    Output dict has the same keys as fit_piecewise_linear for interchangeability.
    """


    smooth_samples = max(3, int(smooth_window * fs))
    smoothed       = uniform_filter1d(distance.astype(float), size=smooth_samples)

    # ── Fit three segments (two breakpoints) ─────────────────────────────────
    model = pwlf.PiecewiseLinFit(t, smoothed)
    breaks = model.fit(3)  # 3 segments → 2 interior breakpoints

    cp1     = float(breaks[1])
    cp2     = float(breaks[2])
    cp1_idx = int(np.argmin(np.abs(t - cp1)))
    cp2_idx = int(np.argmin(np.abs(t - cp2)))

    # ── Extract slopes from model ─────────────────────────────────────────────
    slopes = model.calc_slopes()
    slope1 = float(slopes[0])
    slope2 = float(slopes[1])
    slope3 = float(slopes[2])

    # ── Build fit arrays for each segment (for plotting) ─────────────────────
    def _segment_fit(idx_start, idx_end):
        t_seg = t[idx_start:idx_end + 1]
        y_seg = model.predict(t_seg)
        return t_seg, y_seg

    t1, y1 = _segment_fit(0,       cp1_idx)
    t2, y2 = _segment_fit(cp1_idx, cp2_idx)
    t3, y3 = _segment_fit(cp2_idx, len(t) - 1)

    # ── Derivative for diagnostic consistency with threshold method ───────────
    dt           = np.mean(np.diff(t))
    deriv_smooth = np.gradient(smoothed, dt)

    return {
        "cp1": cp1, "cp2": cp2,
        "cp1_idx": cp1_idx, "cp2_idx": cp2_idx,
        "phase1_slope": slope1, "phase2_slope": slope2, "phase3_slope": slope3,
        "phase1_fit": (t1, y1), "phase2_fit": (t2, y2), "phase3_fit": (t3, y3),
        "smoothed_dist":       smoothed,
        "smoothed_derivative": deriv_smooth,
    }


def overlay_piecewise_fit(
    ax: plt.Axes,
    t: np.ndarray,
    distance: np.ndarray,
    color: str = "magenta",
    lw: float = 3.0,
    linestyle: str = "-",
    show_changepoints: bool = False,
    show_legend: bool = False,
    show_outer_phases: bool = False,
    show_smoothed: bool = False,
    smooth_lw: float = 2.5,
    smooth_window: float = 0.2,
    margin_fraction: float = 0.2,
    extend_phase2: float = 0.0,
    fs: float = 120.0,
    label_prefix: str = "",
) -> Dict:
    """Fit and overlay a piecewise linear model onto an existing axis."""
    if color is None:
        return {}

    fit    = fit_piecewise_linear(t, distance,
                                  smooth_window=smooth_window,
                                  margin_fraction=margin_fraction,
                                  fs=fs)
    prefix = f"{label_prefix} " if label_prefix else ""

    if show_smoothed:
        label = f"{prefix}Smoothed" if show_legend else "_nolegend_"
        ax.plot(t, fit["smoothed_dist"], color=color, lw=smooth_lw,
                linestyle="-", alpha=0.5, label=label, zorder=4)

    for phase_key, phase_label in [
        ("phase1_fit", "Phase 1"),
        ("phase2_fit", "Phase 2"),
        ("phase3_fit", "Phase 3"),
    ]:
        if not show_outer_phases and phase_key in ("phase1_fit", "phase3_fit"):
            continue

        t_seg, y_seg = fit[phase_key]

        if phase_key == "phase2_fit" and extend_phase2 > 0.0:
            # Extrapolate using the fitted slope and intercept
            slope     = fit["phase2_slope"]
            # recompute intercept from first point of segment
            intercept = y_seg[0] - slope * t_seg[0]
            t_ext     = np.array([t_seg[0] - extend_phase2,
                                   t_seg[-1] + extend_phase2])
            t_ext     = np.clip(t_ext, t[0], t[-1])
            y_ext     = slope * t_ext + intercept
            t_seg, y_seg = t_ext, y_ext

        label = f"{prefix}{phase_label} fit" if show_legend else "_nolegend_"
        ax.plot(t_seg, y_seg, color='black', lw=lw, linestyle=linestyle,
                label=label, zorder=5)

        # Annotate slope
        slope = -(y_seg[-1] - y_seg[0]) / (t_seg[-1] - t_seg[0]) if (t_seg[-1] - t_seg[0]) != 0 else 0
        t_mid = (t_seg[0] + t_seg[-1]) / 2
        y_mid = (y_seg[0] + y_seg[-1]) / 2
        is_baseline = "baseline" in label_prefix.lower()
        ax.annotate(
            f"{slope:.1f} px/s",
            xy=(t_seg[-1], y_seg.min()),
            xytext=(4, -10) if is_baseline else (10, 0),
            textcoords='offset points',
            fontsize=20, color=color, va= 'top',
            ha='left',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor=color, alpha=0.9)
        )

    if show_changepoints:
        for cp, cp_label in [(fit["cp1"], "cp1"), (fit["cp2"], "cp2")]:
            ax.axvline(cp, color=color, lw=2.0, linestyle=":", alpha=0.7,
                       label=f"{prefix}{cp_label}={cp:.2f}s" if show_legend
                       else "_nolegend_")
            print(cp)
    
    return fit

def find_and_overlay_settling(
    ax,
    t: np.ndarray,
    distance: np.ndarray,
    deriv_threshold: float = 20.0,
    smooth_window: float = 0.5,
    min_duration: float = 0.5,
    min_start: float = 0.5,
    fs: float = 120.0,
    color: str = "black",
    line_lw: float = 3.0,
    line_alpha: float = 0.8,
    label_prefix: str = "",
) -> Dict:
    """
    Detect the settling region of a distance trace and overlay it on an axis.

    Detection
    ---------
    Re-smooths the raw trace, computes its derivative, then finds the first
    sustained region where |derivative| < deriv_threshold (px/s).

    Overlay
    -------
    - Horizontal dashed line at the mean of the flat region
    - Annotated text box (auto-positioned above/below line) showing:
        * Settling start time
        * Settling distance (mean of flat region)
        * Max deviation from raw trace within flat region
        * Mean deviation from raw trace within flat region

    Parameters
    ----------
    deriv_threshold : absolute derivative threshold in px/s
    smooth_window   : smoothing kernel width in seconds
    min_duration    : minimum duration (s) the stable condition must be sustained
    min_start       : seconds to ignore at the start of the trace
    """
    # ── Re-smooth ─────────────────────────────────────────────────────────────
    smooth_samples = max(3, int(smooth_window * fs))
    smoothed       = uniform_filter1d(distance.astype(float), size=smooth_samples)

    # ── Derivative ────────────────────────────────────────────────────────────
    dt           = np.mean(np.diff(t))
    deriv        = np.gradient(smoothed, dt)
    deriv_smooth = uniform_filter1d(deriv, size=smooth_samples)

    # ── Find first sustained region below threshold ────────────────────────────
    min_start_idx  = int(min_start * fs)
    min_samples    = max(1, int(min_duration * fs))
    stable_mask    = np.abs(deriv_smooth) < deriv_threshold

    flat_start_idx = None
    count          = 0
    for i, val in enumerate(stable_mask):
        if i < min_start_idx:
            continue
        if val:
            count += 1
            if count >= min_samples and flat_start_idx is None:
                flat_start_idx = i - count + 1
        else:
            if flat_start_idx is None:
                count = 0

    if flat_start_idx is None:
        print(f"[find_and_overlay_settling] No stable region found for {label_prefix}")
        return {}

    flat_t   = t[flat_start_idx:]
    flat_raw = distance[flat_start_idx:]

    settling_mean = float(np.mean(flat_raw))
    settling_t    = float(t[flat_start_idx])
    deviations    = np.abs(flat_raw - settling_mean)
    max_dev       = float(np.max(deviations))
    mean_dev      = float(np.mean(deviations))

    # ── Draw smoothed trace ───────────────────────────────────────────────────
    # ax.plot(
    #     t, smoothed,
    #     color=color, linewidth=1.5,
    #     linestyle="-", alpha=0.4,
    #     # label=f"{label_prefix} smoothed" if label_prefix else "Smoothed",
    #     zorder=3,
    # )

    # ── Draw line over flat region only ───────────────────────────────────────
    ax.plot(
        flat_t, np.full_like(flat_t, settling_mean),
        color='black', linewidth=line_lw,
        linestyle="-", alpha=line_alpha,
        # label=f"{label_prefix} settling" if label_prefix else "Settling",
        zorder=4,
    )

    # ── Auto-position annotation above or below line ───────────────────────────
    y_min, y_max = ax.get_ylim()
    space_above  = y_max - settling_mean
    space_below  = settling_mean - y_min

    va       = "bottom" if space_above >= space_below else "top"
    y_offset = 8 if va == "bottom" else -8

    annotation_text = f"{settling_mean:.1f} px"

    va = "top" if "baseline" in label_prefix.lower() else "bottom"
    y_offset = -8 if va == "top" else 8

    ax.annotate(
        annotation_text,
        xy=(0.98, settling_mean),
        xycoords=("axes fraction", "data"),
        xytext=(0, y_offset), textcoords="offset points",
        fontsize=20, color=color, va=va, ha="right",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=color, alpha=0.9),
        clip_on=False,
        zorder=5,
    )

    return {
        "settling_mean":  settling_mean,
        "settling_t":     settling_t,
        "flat_start_idx": flat_start_idx,
        "flat_start_t":   settling_t,
        "max_deviation":  max_dev,
        "mean_deviation": mean_dev,
        "flat_t":         flat_t,
        "flat_raw":       flat_raw,
    }


# =============================================================================
# Single participant
# =============================================================================

def plot_single_participant(
    participant_hierarchy,
    target_key: str = "targets",
    conditions: List[str] = None,
    subplot_per_condition: bool = True,
    show_individual_traces: bool = True,
    show_summary: bool = True,
    use_median: bool = True,
    xlim: Tuple = (0, 5),
    alpha: float = 0.2,
    lw: float = 1.0,
    summary_lw: float = 3.0,
    target_radius: float = 40,
    match_ylim: bool = False,
    fit_piecewise: bool = False,
    piecewise_color: str = "magenta",
    title: str = None,
    padding: bool = True,
    savepath: str = None,
):
    """
    Plot cursor-to-target distance for a single participant.

    subplot_per_condition=True  : one subplot per condition (stacked)
    subplot_per_condition=False : all conditions overlaid on one axis
    """
    if conditions is None:
        conditions = ["baseline", "decoder"]

    trials = participant_hierarchy.get("trials", [])
    groups = _group_trials_by_control(trials)
    pid    = participant_hierarchy.get("participant_id", "?")

    if subplot_per_condition:
        fig, axes = plt.subplots(len(conditions), 1,
                                 figsize=(9, 4.5 * len(conditions)), sharex=True)
        if len(conditions) == 1:
            axes = [axes]
    else:
        fig, ax_single = plt.subplots(figsize=(10, 6))
        axes = [ax_single] * len(conditions)

    fit_results = {}

    for ax, cond in zip(axes, conditions):
        all_t, all_dist, _, _ = _collect_distance_traces(groups[cond], target_key, pad=padding)

        if show_individual_traces:
            for t_rel, dist in zip(all_t, all_dist):
                ax.plot(t_rel, dist, alpha=alpha, lw=lw)

        if show_summary and len(all_dist) > 0:
            summary_t, summary_dist, _, _ = _compute_summary(all_t, all_dist, use_median)
            ax.plot(summary_t, summary_dist, lw=summary_lw, color="black",
                    label=f"{'Median' if use_median else 'Mean'} (n={len(all_dist)})")
            if fit_piecewise:
                fit_results[cond] = overlay_piecewise_fit(
                    ax, summary_t, summary_dist, color=piecewise_color)

        ax.axhline(target_radius, linestyle="--", lw=2, color="red",
                   alpha=0.7, label="Target radius")
        ax.set_ylabel("Distance to target (pixels)")
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.3)
        if subplot_per_condition:
            ax.set_title(f"{cond.capitalize()} trajectories")
        # ax.legend()

    if match_ylim and subplot_per_condition and "baseline" in conditions:
        ref_ylim = axes[conditions.index("baseline")].get_ylim()
        for ax in axes:
            ax.set_ylim(ref_ylim)

    axes[-1].set_xlabel("Time from target onset (s)")
    # fig.suptitle(title or f"{pid}: cursor-to-target distance", fontsize=16)
    plt.tight_layout()

    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")

    return fig, axes, fit_results


# =============================================================================
# Group-level plotting function
# =============================================================================
def plot_group_distance(
    groups: Dict,
    xlim: Tuple = (0, 5),
    lw: float = 3.0,
    use_median: bool = True,
    target_radius: float = 40,
    show_percentile_band: bool = True,
    show_baseline_band: bool = True,
    band_alpha: float = 0.3,
    show_histogram: bool = False,
    bin_width: float = 0.05,
    subplot_per_group: bool = False,
    match_ylim: bool = False,
    ylim_top: float = None,
    title: str = None,
    savepath: str = None,
    show_individual_traces: bool = False,
    individual_lw: float = 1.0,
    individual_alpha: float = 0.25,
):

    group_names = list(groups.keys())

    # ── Layout ────────────────────────────────────────────────────────────────
    if subplot_per_group:
        fig, axes_arr = plt.subplots(len(group_names), 1,
                                     figsize=(12, 4.5 * len(group_names)),
                                     sharex=True)
        if len(group_names) == 1:
            axes_arr = [axes_arr]
        ax_list = list(axes_arr)
        ax_hist = None
    elif show_histogram:
        fig     = plt.figure(figsize=(14, 8))
        gs      = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax_main = fig.add_subplot(gs[0])
        ax_hist = fig.add_subplot(gs[1], sharex=ax_main)
        ax_list = [ax_main] * len(group_names)
        plt.setp(ax_main.get_xticklabels(), visible=False)
    else:
        fig, ax_main = plt.subplots(figsize=(14, 6))
        ax_hist = None
        ax_list = [ax_main] * len(group_names)

    bins        = np.arange(xlim[0], xlim[1] + bin_width, bin_width)
    fit_results = {}
    t_common    = np.linspace(0, 5, 600, endpoint=False)

    for ax, group_name in zip(ax_list, group_names):
        g        = groups[group_name]
        all_t    = g.get("t",    [])
        all_dist = g.get("dist", [])
        colour   = g.get("colour",    None)
        ls       = g.get("linestyle", "-")

        if len(all_dist) == 0:
            continue

        summary_t, summary_dist, p10, p90 = _compute_summary(all_t, all_dist, use_median)
        if summary_t is None:
            continue

        plot_kwargs = dict(lw=lw, linestyle=ls,
                           label=f"{group_name} (n={len(all_dist)})")
        if colour:
            plot_kwargs["color"] = colour

        line, = ax.plot(summary_t, summary_dist, **plot_kwargs)
        if colour is None:
            colour = line.get_color()

        # ── Individual participant traces ──────────────────────────────────
        if show_individual_traces:
            participant_traces = g.get("participant_traces", [])
            for i, p_trace in enumerate(participant_traces):
                p_trace = np.asarray(p_trace)
                # pad/trim to 600
                if len(p_trace) < 600:
                    p_trace = np.concatenate(
                        [p_trace, np.full(600 - len(p_trace), p_trace[-1])]
                    )
                elif len(p_trace) > 600:
                    p_trace = p_trace[:600]
                ax.plot(
                    t_common, p_trace,
                    color=colour, lw=individual_lw, alpha=individual_alpha,
                    linestyle=ls, label="_nolegend_",
                )

        if show_percentile_band:
            if group_name.lower() == "baseline":
                if show_baseline_band:
                    ax.fill_between(summary_t, p10, p90, color=colour, alpha=band_alpha)
            else:
                ax.fill_between(summary_t, p10, p90, color=colour, alpha=band_alpha)

        if show_histogram and ax_hist is not None:
            acq_times = g.get("acq_times", [])
            n_targets = g.get("n_targets", 0)
            if len(acq_times) > 0 and n_targets > 0:
                counts, edges = np.histogram(acq_times, bins=bins)
                ax_hist.bar(edges[:-1], counts / n_targets, width=bin_width,
                            align="edge", color=colour, alpha=1,
                            label=group_name)

    ax.axhline(target_radius, linestyle="--", lw=2, color="red",
                alpha=0.7)#, label="Inside target")
    ax.set_ylabel("Distance to target (pixels)")
    ax.set_xlim(*xlim)
    # ax.set_ylim(top=600)
    if ylim_top is not None:
        ax.set_ylim(top=ylim_top)
    ax.grid(True, alpha=0.3)
    ax.legend()
    if subplot_per_group:
        ax.set_title(group_name)

    if match_ylim and subplot_per_group:
        lims = [ax.get_ylim() for ax in ax_list]
        ylim = (min(y[0] for y in lims), max(y[1] for y in lims))
        for ax in ax_list:
            ax.set_ylim(ylim)

    bottom_ax = ax_hist if (show_histogram and ax_hist is not None) else ax_list[-1]
    bottom_ax.set_xlabel("Time from target onset (s)")

    if show_histogram and ax_hist is not None:
        ax_hist.set_ylabel("Normalised\nNo. of pops")
        ax_hist.set_xlim(*xlim)
        ax_hist.grid(True, alpha=0.3)

    unique_axes = list(dict.fromkeys(ax_list))
    if title:
        if len(unique_axes) > 1:
            fig.suptitle(title, fontsize=16)
        else:
            unique_axes[0].set_title(title)

    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")
    
    # ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))

    all_axes = unique_axes + ([ax_hist] if ax_hist is not None else [])
    return fig, all_axes, fit_results


def plot_group_distance_with_overlay(
    groups: Dict,
    xlim: Tuple = (0, 5),
    lw: float = 3.0,
    use_median: bool = True,
    target_radius: float = 40,
    show_percentile_band: bool = False,
    band_alpha: float = 0.3,
    show_histogram: bool = False,
    bin_width: float = 0.05,
    piecewise_colors: Dict = None,
    subplot_per_group: bool = False,
    match_ylim: bool = False,
    ylim_top: float = None,
    ylim_bottom: float = -50,       # none
    title: str = None,
    savepath: str = None,
):
    if piecewise_colors is None:
        piecewise_colors = {}

    group_names = list(groups.keys())

    # ── Layout ────────────────────────────────────────────────────────────────
    if subplot_per_group:
        fig, axes_arr = plt.subplots(len(group_names), 1,
                                     figsize=(14, 0.5+ 4.5 * len(group_names)),              # figsize=(12, 4.5 * len(group_names)),
                                     sharex=True)
        if len(group_names) == 1:
            axes_arr = [axes_arr]
        ax_list = list(axes_arr)
        ax_hist = None
    elif show_histogram:
        fig     = plt.figure(figsize=(14, 8))
        gs      = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax_main = fig.add_subplot(gs[0])
        ax_hist = fig.add_subplot(gs[1], sharex=ax_main)
        ax_list = [ax_main] * len(group_names)
        plt.setp(ax_main.get_xticklabels(), visible=False)
    else:
        fig, ax_main = plt.subplots(figsize=(13.5, 6.3))
        ax_hist = None
        ax_list = [ax_main] * len(group_names)

    bins        = np.arange(xlim[0], xlim[1] + bin_width, bin_width)
    fit_results = {}

    for ax, group_name in zip(ax_list, group_names):
        g        = groups[group_name]
        all_t    = g.get("t",    [])
        all_dist = g.get("dist", [])
        colour   = g.get("colour",    None)
        ls       = g.get("linestyle", "-")

        if len(all_dist) == 0:
            continue

        summary_t, summary_dist, p10, p90 = _compute_summary(all_t, all_dist, use_median)
        if summary_t is None:
            continue

        plot_kwargs = dict(lw=lw, linestyle=ls, alpha=0.35,
                           label=f"{group_name} (n={len(all_dist)})")
        if colour:
            plot_kwargs["color"] = colour

        line, = ax.plot(summary_t, summary_dist, **plot_kwargs)
        if colour is None:
            colour = line.get_color()

        if show_percentile_band:
            ax.fill_between(summary_t, p10, p90, color=colour, alpha=band_alpha * 0.5)

        pc = piecewise_colors.get(group_name, colour)
        fit_results[group_name] = overlay_piecewise_fit(
            ax, summary_t, summary_dist,
            color=pc, label_prefix=group_name,
        )

        find_and_overlay_settling(
            ax, summary_t, summary_dist,
            label_prefix=group_name,
            color=colour,
        )

        if show_histogram and ax_hist is not None:
            acq_times = g.get("acq_times", [])
            n_targets = g.get("n_targets", 0)
            if len(acq_times) > 0 and n_targets > 0:
                counts, edges = np.histogram(acq_times, bins=bins)
                ax_hist.bar(edges[:-1], counts / n_targets, width=bin_width,
                            align="edge", color=colour, alpha=1,
                            label=group_name)

    ax.axhline(target_radius, linestyle="--", lw=2, color="red",
                alpha=0.3, label="Inside radius")
    ax.set_ylabel("Distance to target (pixels)")
    ax.set_xlim(*xlim)
    if ylim_top is not None:
        ax.set_ylim(top=ylim_top)
    if ylim_bottom is not None:
        ax.set_ylim(bottom=ylim_bottom)
    ax.grid(True, alpha=0.3)
    ax.legend()
    if subplot_per_group:
        ax.set_title(group_name)

    if match_ylim and subplot_per_group:
        lims = [ax.get_ylim() for ax in ax_list]
        ylim = (min(y[0] for y in lims), max(y[1] for y in lims))
        for ax in ax_list:
            ax.set_ylim(ylim)

    bottom_ax = ax_hist if (show_histogram and ax_hist is not None) else ax_list[-1]
    bottom_ax.set_xlabel("Time from target onset (s)")

    if show_histogram and ax_hist is not None:
        ax_hist.set_ylabel("Normalised\nnumber of pops")
        ax_hist.set_xlim(*xlim)
        ax_hist.grid(True, alpha=0.3)

    unique_axes = list(dict.fromkeys(ax_list))
    if title:
        if len(unique_axes) > 1:
            fig.suptitle(title)
        else:
            unique_axes[0].set_title(title)

    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")

    all_axes = unique_axes + ([ax_hist] if ax_hist is not None else [])
    return fig, all_axes, fit_results

# =============================================================================
# two participants
# =============================================================================

def plot_two_participant_comparison(
    master_data: dict,
    pid1: str,
    pid2: str,
    trial_ids_bl: set = BASELINE_TRIAL_IDS,
    trial_ids_dc: set = DECODER_TRIAL_IDS,
    fs: float = 120.0,
    show_overlay: bool = False,
    savepath: str = None,
):
    """
    Plot median distance traces for two participants (pid1, pid2) in two
    vertically stacked subplots. Each subplot overlays baseline and decoder
    conditions, with an optional piecewise linear fit.

    Parameters
    ----------
    master_data     : the master hierarchy dict
    pid1, pid2      : participant IDs to compare (e.g. "P01", "P07")
    trial_ids_bl    : set of trial IDs to treat as baseline
    trial_ids_dc    : set of trial IDs to treat as decoder
    fs              : sampling frequency (Hz)
    show_piecewise  : if True, overlay piecewise fit and annotate slope/CPs
    savepath        : optional path to save the figure
    """
    participants = master_data
    t_common = np.linspace(0, 5, 600, endpoint=False)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    conditions = [
        (trial_ids_bl, "baseline", "steelblue"),
        (trial_ids_dc, "decoder",  "darkorange"),
    ]

    for ax, pid in zip(axes, [pid1, pid2]):
        stuck_num=0
        if pid not in participants:
            ax.set_title(f"{pid} — not found in master_data", fontsize=10)
            continue

        p_obj = participants[pid]
        fit_annotations = []

        for trial_ids, condition, colour in conditions:
            # ── Build median trace ────────────────────────────────────────
            dist_traces = []
            for trial in p_obj["trials"]:
                if trial["trial_id"] not in trial_ids:
                    continue
                if trial["control_label"] != condition:
                    continue
                for target in trial["targets"]:
                    if target["flags"]["stuck"]:
                        stuck_num+=1
                        continue
                    dist = np.asarray(target["distance_trace"]["distance"])
                    if len(dist) == 0:
                        continue
                    if len(dist) < 600:
                        dist = np.concatenate(
                            [dist, np.full(600 - len(dist), dist[-1])]
                        )
                    elif len(dist) > 600:
                        dist = dist[:600]
                    dist_traces.append(dist)

            if len(dist_traces) == 0:
                continue

            median_dist = np.median(np.vstack(dist_traces), axis=0)

            for trace in dist_traces:
                ax.plot(t_common, trace, color=colour, lw=0.5, alpha=0.1,
                        label="_nolegend_")

            # ── Plot median trace ─────────────────────────────────────────
            ax.plot(t_common, median_dist, color=colour, lw=2.5,
                    label=condition.capitalize())

            # ── Piecewise fit ─────────────────────────────────────────────
            if show_overlay:
                try:
                    fit = fit_piecewise_linear(t_common, median_dist, fs=fs)

                    for phase_key, phase_colour in [
                        ("phase1_fit", "gray"),
                        ("phase2_fit", colour),
                        ("phase3_fit", "gray"),
                    ]:
                        t_seg, y_seg = fit[phase_key]
                        ax.plot(t_seg, y_seg, color=phase_colour, lw=1.5,
                                linestyle="--", alpha=0.8,
                                label="_nolegend_")

                    ax.axvline(fit["cp1"], color=colour, lw=1,
                               linestyle=":", alpha=0.5)
                    ax.axvline(fit["cp2"], color=colour, lw=1,
                               linestyle=":", alpha=0.5)

                    fit_annotations.append(
                        f"{condition}: slope={fit['phase2_slope']:.0f} px/s  "
                        f"cp1={fit['cp1']:.2f}s  cp2={fit['cp2']:.2f}s"
                    )

                except Exception as e:
                    fit_annotations.append(f"{condition}: fit failed ({e})")

        title = f"{pid}: {stuck_num}/50 rounds stuck"
        if fit_annotations:
            title += "\n" + "   |   ".join(fit_annotations)
        ax.set_title(title)

        ax.axhline(40, linestyle="--", lw=1, color="red", alpha=0.5)
        ax.set_ylabel("Distance (px)")

        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 5)
    
    
    axes[0].set_ylim(0, 600)
    axes[1].set_ylim(0, 800)
        

    axes[-1].set_xlabel("Time from target onset (s)")
    axes[0].legend(loc="upper right")
    # fig.suptitle(
    #     f"Piecewise fit comparison — {pid1} vs {pid2}", fontsize=13
    # )
    plt.tight_layout()

    if savepath:
        plt.savefig(savepath, dpi=150, bbox_inches="tight")

    return fig, axes



# plots all participant trajectory performance plots individually
def plot_participant_piecewise_diagnostics(
    master_data: dict,
    trial_ids_bl: set = BASELINE_TRIAL_IDS,
    trial_ids_dc: set = DECODER_TRIAL_IDS,
    fs: float = 120.0,
    savepath: str = None,
    skip_stuck=False
):
    """
    For each participant, plot their median distance trace for baseline and
    decoder conditions side by side, with the piecewise linear fit overlaid.
    Useful for diagnosing mis-segmentation in phase2_slope estimates.
    """
    participants = master_data
    pids         = sorted(participants.keys())
    n            = len(pids)
    t_common     = np.linspace(0, 5, 600, endpoint=False)

    fig, axes = plt.subplots(n, 2, figsize=(14, 3.5 * n), sharex=True)
    if n == 1:
        axes = np.expand_dims(axes, 0)

    for row, pid in enumerate(pids):
        p_obj = participants[pid]

        for col, (trial_ids, condition, colour) in enumerate([
            (trial_ids_bl, "baseline", "steelblue"),
            (trial_ids_dc, "decoder",  "darkorange"),
        ]):
            ax = axes[row, col]

            # ── Build median trace ────────────────────────────────────────
            dist_traces = []
            for trial in p_obj["trials"]:
                if trial["trial_id"] not in trial_ids:
                    continue
                if trial["control_label"] != condition:
                    continue
                for target in trial["targets"]:
                    if target["flags"]["stuck"] and skip_stuck:
                        continue
                    dist = np.asarray(target["distance_trace"]["distance"])
                    if len(dist) == 0:
                        continue
                    if len(dist) < 600:
                        dist = np.concatenate(
                            [dist, np.full(600 - len(dist), dist[-1])]
                        )
                    elif len(dist) > 600:
                        dist = dist[:600]
                    dist_traces.append(dist)

            if len(dist_traces) == 0:
                ax.set_title(f"{pid} — {condition} (no data)")
                continue

            

            dist_mat    = np.vstack(dist_traces)
            median_dist = np.median(dist_mat, axis=0)

            # ── Plot individual traces ────────────────────────────────────
            for trace in dist_traces:
                ax.plot(t_common, trace, color=colour, lw=0.5, alpha=0.15,
                        label="_nolegend_")

            # ── Plot median ───────────────────────────────────────────────
            ax.plot(t_common, median_dist, color=colour, lw=2.5,
                    label="Median")

            # ── Fit and overlay piecewise ─────────────────────────────────
            try:
                fit = fit_piecewise_linear(t_common, median_dist, fs=fs)

                for phase_key, phase_colour in [
                    ("phase1_fit", "gray"),
                    ("phase2_fit", "red"),
                    ("phase3_fit", "gray"),
                ]:
                    t_seg, y_seg = fit[phase_key]
                    ax.plot(t_seg, y_seg, color=phase_colour, lw=2,
                            linestyle="--", label="_nolegend_")

                # Mark changepoints
                ax.axvline(fit["cp1"], color="black", lw=1, linestyle=":",
                           alpha=0.7)
                ax.axvline(fit["cp2"], color="black", lw=1, linestyle=":",
                           alpha=0.7)

                # Annotate phase 2 slope
                ax.set_title(
                    f"{pid} — {condition}  |  "
                    f"slope={fit['phase2_slope']:.0f} px/s  "
                    f"cp1={fit['cp1']:.2f}s  cp2={fit['cp2']:.2f}s",
                    fontsize=9,
                )

            except Exception as e:
                ax.set_title(f"{pid} — {condition}  |  fit failed: {e}",
                             fontsize=9)

            ax.axhline(40, linestyle="--", lw=1, color="red", alpha=0.5)
            ax.set_ylabel("Distance (px)")
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 5)

    for ax in axes[-1]:
        ax.set_xlabel("Time from target onset (s)")

    fig.suptitle("Per-participant piecewise fit diagnostics", fontsize=14)
    plt.tight_layout()

    if savepath:
        plt.savefig(savepath, dpi=150, bbox_inches="tight")

    return fig, axes


# =============================================================================
# Trial progression metrics (unique layout — twin axes) practice
# =============================================================================


def plot_trial_progression_metrics(
    master_data,
    condition="decoder",
    metric="accumulated_error",
    target_key="targets",
    lw=2.5,
    marker="o",
    markersize=8,
    savepath=None,
    skip_stuck=False,
):
    METRIC_LABELS = {
        "steady_state_error": "Steady-state error (px)",
        "accumulated_error":  "Accumulated error (px)",
    }

    if condition == "decoder":
        trial_ids = [6, 8, 10, 12, 14]
    elif condition == "baseline":
        trial_ids = [7, 9, 11, 13, 15]
    else:
        raise ValueError(f"condition must be 'decoder' or 'baseline', got '{condition}'")

    medians, p25s, p75s                      = [], [], []
    stuck_props, stuck_ci_low, stuck_ci_high = [], [], []

    for tid in trial_ids:
        values  = []
        n_total = 0
        n_stuck = 0

        for p in master_data.values():
            for trial in p.get("trials", []):
                if trial.get("trial_id") != tid:
                    continue
                for targ in trial.get(target_key, []):
                    n_total += 1
                    if targ.get("flags", {}).get("stuck"):
                        n_stuck += 1
                        if skip_stuck:
                            continue 
                    val = targ.get("metrics", {}).get(metric, np.nan)
                    if not np.isnan(val):
                        values.append(val)

        if values:
            medians.append(np.median(values))
            p25s.append(np.percentile(values, 25))
            p75s.append(np.percentile(values, 75))
        else:
            medians.append(np.nan)
            p25s.append(np.nan)
            p75s.append(np.nan)

        if n_total > 0:
            p_hat  = n_stuck / n_total
            z      = 1.96
            denom  = 1 + z**2 / n_total
            centre = (p_hat + z**2 / (2 * n_total)) / denom
            half   = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n_total
                                            + z**2 / (4 * n_total**2))
            stuck_props.append(p_hat)
            stuck_ci_low.append(max(0.0, centre - half))
            stuck_ci_high.append(min(1.0, centre + half))
        else:
            stuck_props.append(np.nan)
            stuck_ci_low.append(np.nan)
            stuck_ci_high.append(np.nan)

    medians        = np.array(medians)
    p25s           = np.array(p25s)
    p75s           = np.array(p75s)
    stuck_props    = np.array(stuck_props)
    stuck_ci_low   = np.array(stuck_ci_low)
    stuck_ci_high  = np.array(stuck_ci_high)
    x              = np.arange(len(trial_ids))
    x_labels       = [f"{i+1}" for i in range(len(trial_ids))]

    # ── Regression: metric ────────────────────────────────────────────────────
    valid_m                            = ~np.isnan(medians)
    slope_m, intercept_m, r_m, p_m, _ = stats.linregress(x[valid_m], medians[valid_m])
    r2_m                               = r_m ** 2
    x_fit                              = np.linspace(x[valid_m][0], x[valid_m][-1], 100)
    y_fit_m                            = slope_m * x_fit + intercept_m
    p_str_m = "p < 0.001" if p_m < 0.001 else f"p = {p_m:.3f}"

    # ── Regression: stuck proportion ─────────────────────────────────────────
    valid_s                            = ~np.isnan(stuck_props)
    slope_s, intercept_s, r_s, p_s, _ = stats.linregress(x[valid_s], stuck_props[valid_s])
    r2_s                               = r_s ** 2
    y_fit_s                            = slope_s * x_fit + intercept_s
    p_str_s = "p < 0.001" if p_s < 0.001 else f"p = {p_s:.3f}"

    # ── Figure 1: metric ──────────────────────────────────────────────────────
    colour_ss = "darkorange"
    fig_m, ax_m = plt.subplots(figsize=(7, 5))
    ax_m.errorbar(x, medians,
                  yerr=np.array([medians - p25s, p75s - medians]),
                  lw=0.001, color=colour_ss, marker=marker, markersize=markersize,
                  capsize=4, capthick=1.5, elinewidth=1.5)
    ax_m.plot(x_fit, y_fit_m, color=colour_ss, lw=lw, linestyle="--", zorder=3)
    ax_m.annotate(
        f"$R^2$ = {r2_m:.3f}\n{p_str_m}",
        xy=(0.03, 0.83), xycoords="axes fraction",
        fontsize=20, color=colour_ss,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=colour_ss, alpha=0.8)
    )
    ax_m.set_xlabel("Decoder trial")
    ax_m.set_ylabel(METRIC_LABELS.get(metric, metric))
    # ax_m.set_title(METRIC_LABELS.get(metric, metric))
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(x_labels)
    ax_m.set_ylim(bottom=0)
    ax_m.grid(True, alpha=0.3)
    plt.tight_layout()
    if savepath:
        fig_m.savefig(f"{savepath}_metric", dpi=300, bbox_inches="tight")
    plt.show()

    # ── Figure 2: stuck proportion ────────────────────────────────────────────
    colour_stuck = "red"
    fig_s, ax_s = plt.subplots(figsize=(7, 5))
    ax_s.errorbar(x, stuck_props,
                  yerr=np.array([stuck_props - stuck_ci_low,
                                 stuck_ci_high - stuck_props]),
                  lw=0.001, color=colour_stuck, marker=marker, markersize=markersize,
                  capsize=4, capthick=1.5, elinewidth=1.5)
    ax_s.plot(x_fit, y_fit_s, color=colour_stuck, lw=lw, linestyle="--", zorder=3)
    ax_s.annotate(
        f"$R^2$ = {r2_s:.3f}\n{p_str_s}",
        xy=(0.03, 0.83), xycoords="axes fraction",
        fontsize=20, color=colour_stuck,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=colour_stuck, alpha=0.8)
    )
    ax_s.set_xlabel("Decoder trial")
    ax_s.set_ylabel("Stuck proportion")
    # ax_s.set_title("Stuck proportion")
    ax_s.set_xticks(x)
    ax_s.set_xticklabels(x_labels)
    ax_s.set_ylim(0.0, 1.0)
    ax_s.grid(True, alpha=0.3)
    plt.tight_layout()
    if savepath:
        fig_s.savefig(f"{savepath}_stuck", dpi=300, bbox_inches="tight")
    plt.show()

    return fig_m, ax_m, fig_s, ax_s



def plot_trial_progression_metrics_suspicious_vs_naive(
    naive_data,
    suspicious_data,
    condition="decoder",
    metric="accumulated_error",
    target_key="targets",
    lw=2.5,
    marker="o",
    markersize=8,
    savepath=None,
    skip_stuck=False,
):
    """
    Same as plot_trial_progression_metrics but overlays naive vs suspicious
    participants on the same axes.

    Parameters
    ----------
    naive_data       : pre-filtered dict of naive participants
    suspicious_data  : pre-filtered dict of suspicious participants
    """
    METRIC_LABELS = {
        "steady_state_error": "Steady-state error (px)",
        "accumulated_error":  "Accumulated error (px)",
    }

    if condition == "decoder":
        trial_ids = [6, 8, 10, 12, 14]
    elif condition == "baseline":
        trial_ids = [7, 9, 11, 13, 15]
    else:
        raise ValueError(f"condition must be 'decoder' or 'baseline', got '{condition}'")

    colours = {"naive": "darkgreen", "suspicious": "darkviolet"}

    def _gather(master_data):
        medians, p25s, p75s                      = [], [], []
        stuck_props, stuck_ci_low, stuck_ci_high = [], [], []

        for tid in trial_ids:
            values  = []
            n_total = 0
            n_stuck = 0

            for p in master_data.values():
                for trial in p.get("trials", []):
                    if trial.get("trial_id") != tid:
                        continue
                    for targ in trial.get(target_key, []):
                        n_total += 1
                        if targ.get("flags", {}).get("stuck"):
                            n_stuck += 1
                            if skip_stuck:
                                continue
                        val = targ.get("metrics", {}).get(metric, np.nan)
                        if not np.isnan(val):
                            values.append(val)

            if values:
                medians.append(np.median(values))
                p25s.append(np.percentile(values, 25))
                p75s.append(np.percentile(values, 75))
            else:
                medians.append(np.nan)
                p25s.append(np.nan)
                p75s.append(np.nan)

            if n_total > 0:
                p_hat  = n_stuck / n_total
                z      = 1.96
                denom  = 1 + z**2 / n_total
                centre = (p_hat + z**2 / (2 * n_total)) / denom
                half   = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n_total
                                                + z**2 / (4 * n_total**2))
                stuck_props.append(p_hat)
                stuck_ci_low.append(max(0.0, centre - half))
                stuck_ci_high.append(min(1.0, centre + half))
            else:
                stuck_props.append(np.nan)
                stuck_ci_low.append(np.nan)
                stuck_ci_high.append(np.nan)

        return (
            np.array(medians), np.array(p25s), np.array(p75s),
            np.array(stuck_props), np.array(stuck_ci_low), np.array(stuck_ci_high),
        )

    groups = {
        "naive":      (naive_data,      colours["naive"]),
        "suspicious": (suspicious_data, colours["suspicious"]),
    }

    x        = np.arange(len(trial_ids))
    x_labels = [f"{i+1}" for i in range(len(trial_ids))]

    # ── Figure 1: metric ──────────────────────────────────────────────────────
    fig_m, ax_m = plt.subplots(figsize=(7, 5))

    for label, (data, colour) in groups.items():
        medians, p25s, p75s, _, _, _ = _gather(data)
        valid   = ~np.isnan(medians)
        slope, intercept, r, p, _   = stats.linregress(x[valid], medians[valid])
        r2      = r ** 2
        x_fit   = np.linspace(x[valid][0], x[valid][-1], 100)
        y_fit   = slope * x_fit + intercept
        p_str   = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        n       = len(data)

        ax_m.errorbar(x, medians,
                      yerr=np.array([medians - p25s, p75s - medians]),
                      lw=0.00, color=colour, marker=marker, markersize=markersize,
                      capsize=4, capthick=1.5, elinewidth=1.5,
                      label=f"{label.capitalize()[0]} (n={n})")
        ax_m.plot(x_fit, y_fit, color=colour, lw=lw, linestyle="--", zorder=3)
        ax_m.annotate(
            f"$R^2$={r2:.3f}\n{p_str}",
            xy=(0.05+ 0.28 * list(groups.keys()).index(label), 0.83),
            xycoords="axes fraction",
            fontsize=20, color=colour,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=colour, alpha=0.8)
        )

    ax_m.set_xlabel("Decoder trial")
    ax_m.set_ylabel(METRIC_LABELS.get(metric, metric))
    # ax_m.set_title(f"{METRIC_LABELS.get(metric, metric)}: Naive vs Suspicious")
    ax_m.set_xticks(x)
    ax_m.set_ylim(0,500)
    ax_m.set_xticklabels(x_labels)
    ax_m.set_ylim(bottom=0)
    ax_m.grid(True, alpha=0.3)
    ax_m.legend()
    plt.tight_layout()
    if savepath:
        fig_m.savefig(f"{savepath}_metric", dpi=300, bbox_inches="tight")
    plt.show()

    # ── Figure 2: stuck proportion ────────────────────────────────────────────
    fig_s, ax_s = plt.subplots(figsize=(7, 5))

    for label, (data, colour) in groups.items():
        _, _, _, stuck_props, stuck_ci_low, stuck_ci_high = _gather(data)
        valid   = ~np.isnan(stuck_props)
        slope, intercept, r, p, _                         = stats.linregress(x[valid], stuck_props[valid])
        r2      = r ** 2
        x_fit   = np.linspace(x[valid][0], x[valid][-1], 100)
        y_fit   = slope * x_fit + intercept
        p_str   = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        n       = len(data)

        ax_s.errorbar(x, stuck_props,
                      yerr=np.array([stuck_props - stuck_ci_low,
                                     stuck_ci_high - stuck_props]),
                      lw=0.00, color=colour, marker=marker, markersize=markersize,
                      capsize=4, capthick=1.5, elinewidth=1.5,
                      label=f"{label.capitalize()[0]} (n={n})")
        ax_s.plot(x_fit, y_fit, color=colour, lw=lw, linestyle="--", zorder=3)
        ax_s.annotate(
            f"$R^2$={r2:.3f}\n{p_str}",
            xy=(0.05 + 0.28 * list(groups.keys()).index(label), 0.83),
            xycoords="axes fraction",
            fontsize=20, color=colour,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=colour, alpha=0.8)
        )

    ax_s.set_xlabel("Decoder trial")
    ax_s.set_ylabel("Stuck proportion")
    # ax_s.set_title("Stuck proportion: Naive vs Suspicious")
    ax_s.set_xticks(x)
    ax_s.set_xticklabels(x_labels)
    ax_s.set_ylim(0.0, 1.2)
    ax_s.grid(True, alpha=0.3)
    ax_s.legend(loc="upper right")
    plt.tight_layout()
    if savepath:
        fig_s.savefig(f"{savepath}_stuck", dpi=300, bbox_inches="tight")
    plt.show()

    return fig_m, ax_m, fig_s, ax_s





# =============================================================================
# Summary: print summary and significance of inputted data
# =============================================================================


def print_numerical_summary(main_participants=None, suspicious_participants=None, naive_participants=None,
                           include_reFIT=False,
                           fs: float = 120.0,
                           deriv_threshold: float = 20.0,
                           smooth_window: float = 0.5,
                           min_duration: float = 0.5,
                           min_start: float = 0.5,
                           target_key: str = "targets",
                           skip_stuck: bool=False):
    """
    Prints a summary table of pursuit/settling metrics, one row per condition,
    followed by pairwise significance tests.

    Conditions
    ----------
    Baseline   : get_main_participants(),       trial_ids {1,2,3,4,5,7,9,11,13,15}
    Decoder    : get_main_participants(),        trial_ids {6,8,10,12,14}
    Naive      : get_naive_participants(),       trial_ids {6,8,10,12,14}
    Suspicious : get_suspicious_participants(),  trial_ids {6,8,10,12,14}
    Refit      : get_main_participants(),        trial_ids {16}

    Aggregation
    -----------
    For each participant, median trace across all non-stuck targets in the
    condition is computed. Metrics are then extracted from that median trace.
    The reported value is the median across participants; IQR in brackets.

    Significance tests
    ------------------
    Paired comparisons (same participants): Wilcoxon signed-rank test.
    Unpaired comparisons (different groups): Mann-Whitney U test.
    No correction for multiple comparisons applied.

    Metrics
    -------
    Pursuit speed  : -phase2_slope from piecewise linear fit (px/s)
    Settling mean  : mean distance in the flat/settled region (px)
    Mean deviation : mean absolute deviation from settling mean in flat region (px)
    Max deviation  : max absolute deviation from settling mean in flat region (px)
    """



    t_common = np.linspace(0, 5, 600, endpoint=False)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _compute_settling(distance: np.ndarray):
        """Returns (settling_mean, mean_dev, max_dev) or (nan, nan, nan)."""
        smooth_samples = max(3, int(smooth_window * fs))
        smoothed       = uniform_filter1d(distance.astype(float), size=smooth_samples)
        dt             = np.mean(np.diff(t_common))
        deriv          = np.gradient(smoothed, dt)
        deriv_smooth   = uniform_filter1d(deriv, size=smooth_samples)

        min_start_idx = int(min_start * fs)
        min_samples   = max(1, int(min_duration * fs))
        stable_mask   = np.abs(deriv_smooth) < deriv_threshold

        flat_start_idx = None
        count          = 0
        for i, val in enumerate(stable_mask):
            if i < min_start_idx:
                continue
            if val:
                count += 1
                if count >= min_samples and flat_start_idx is None:
                    flat_start_idx = i - count + 1
            else:
                if flat_start_idx is None:
                    count = 0

        if flat_start_idx is None:
            return np.nan, np.nan, np.nan

        flat_raw      = distance[flat_start_idx:]
        settling_mean = float(np.mean(flat_raw))
        abs_dev       = np.abs(flat_raw - settling_mean)
        mean_dev      = float(np.mean(abs_dev))
        max_dev       = float(np.max(abs_dev))
        return settling_mean, mean_dev, max_dev

    def _participant_metrics(p_obj, trial_ids):
        """
        For one participant, pool all non-stuck target distance traces across
        the given trial_ids, take the median trace, and return metric dict.
        Returns None if no valid data.
        """
        dist_traces = []
        for trial in p_obj.get("trials", []):
            if trial.get("trial_id") not in trial_ids:
                continue
            for targ in trial.get(target_key, []):
                if targ.get("flags", {}).get("stuck") and skip_stuck:
                    continue
                dist = np.asarray(targ["distance_trace"]["distance"])
                if len(dist) == 0:
                    continue
                if len(dist) < 600:
                    dist = np.concatenate([dist, np.full(600 - len(dist), dist[-1])])
                elif len(dist) > 600:
                    dist = dist[:600]
                dist_traces.append(dist)

        if len(dist_traces) == 0:
            return None

        p_median = np.median(np.vstack(dist_traces), axis=0)

        try:
            fit           = fit_piecewise_linear(t_common, p_median, fs=fs)
            pursuit_speed = -fit["phase2_slope"]
        except Exception:
            pursuit_speed = np.nan

        settling_mean, mean_dev, max_dev = _compute_settling(p_median)

        return dict(pursuit_speed=pursuit_speed,
                    settling_mean=settling_mean,
                    mean_dev=mean_dev,
                    max_dev=max_dev)

    def _condition_stats(participants, trial_ids):
        """
        Returns (aggregated stats dict, per-participant values dict keyed by pid).
        """
        keys      = ["pursuit_speed", "settling_mean", "mean_dev", "max_dev"]
        collected = {k: [] for k in keys}
        per_pid   = {}

        for pid, p_obj in participants.items():
            m = _participant_metrics(p_obj, trial_ids)
            if m is None:
                continue
            per_pid[pid] = m
            for k in keys:
                if not np.isnan(m[k]):
                    collected[k].append(m[k])

        out = {}
        for k in keys:
            vals = np.array(collected[k])
            if len(vals) == 0:
                out[k] = (np.nan, np.nan, np.nan)
            else:
                out[k] = (
                    float(np.nanmedian(vals)),
                    float(np.nanpercentile(vals, 25)),
                    float(np.nanpercentile(vals, 75)),
                )
        out["n"] = len(collected["pursuit_speed"])
        return out, per_pid

    # ── Define conditions ─────────────────────────────────────────────────────
    conditions = [
        ("Baseline",   main_participants,       {1, 2, 3, 4, 5, 7, 9, 11, 13, 15}),
        ("Decoder",    main_participants,        {6, 8, 10, 12, 14}),
        ("Naive",      naive_participants,       {6, 8, 10, 12, 14}),
        ("Suspicious", suspicious_participants,  {6, 8, 10, 12, 14}),
    ]

    if include_reFIT:
        conditions.append(("Refit",      main_participants,        {16}),)

    conditions = [c for c in conditions if c[1] is not None]

    # ── Compute ───────────────────────────────────────────────────────────────

    rows     = []
    pid_data = {}
    per_pids = {}  # store for settling diagnostics
    for label, participants, trial_ids in conditions:
        stats, per_pid = _condition_stats(participants, trial_ids)
        rows.append((label, stats))
        pid_data[label] = per_pid
        per_pids[label] = per_pid

    # ── Print summary table ───────────────────────────────────────────────────

    def _fmt(tup):
        med, p25, p75 = tup
        if np.isnan(med):
            return "—"
        return f"{med:.1f} [{p25:.1f}, {p75:.1f}]"

    col_w       = 28
    label_w     = 12
    metric_cols = ["pursuit_speed", "settling_mean", "mean_dev", "max_dev"]
    headers     = ["Pursuit (px/s)", "Settling (px)", "Mean dev (px)", "Max dev (px)"]

    header_line = f"{'Condition':<{label_w}}{'N':>4}  " + "  ".join(
        f"{h:^{col_w}}" for h in headers
    )
    sep = "-" * len(header_line)
    print(sep)
    print(header_line)
    print(sep)

    for label, stats in rows:
        row = f"{label:<{label_w}}{stats['n']:>4}  " + "  ".join(
            f"{_fmt(stats[k]):^{col_w}}" for k in metric_cols
        )
        print(row)

    print(sep)
    print("Values: median [IQR]  |  IQR = [25th, 75th percentile]")


    print("\nSettling valid counts (participants with non-NaN settling mean):")
    for label, _, _ in conditions:
        per_pid = per_pids[label]
        total   = len(per_pid)
        valid   = sum(1 for m in per_pid.values() if not np.isnan(m["settling_mean"]))
        print(f"  {label:<12}: {valid} / {total}")

    # ── Significance tests ────────────────────────────────────────────────────

    def _run_wilcoxon(pid_dict_a, pid_dict_b, metric):
        """Paired Wilcoxon on matched participants."""
        shared = sorted(set(pid_dict_a) & set(pid_dict_b))
        a = np.array([pid_dict_a[p][metric] for p in shared])
        b = np.array([pid_dict_b[p][metric] for p in shared])
        mask = ~np.isnan(a) & ~np.isnan(b)
        a, b = a[mask], b[mask]
        if len(a) < 4:
            return np.nan, len(a)
        try:
            _, p = wilcoxon(a, b, zero_method='wilcox')
        except ValueError:
            return np.nan, len(a)
        return p, len(a)

    def _run_mannwhitney(pid_dict_a, pid_dict_b, metric):
        """Unpaired Mann-Whitney U on two independent groups."""
        a = np.array([v[metric] for v in pid_dict_a.values() if not np.isnan(v[metric])])
        b = np.array([v[metric] for v in pid_dict_b.values() if not np.isnan(v[metric])])
        if len(a) < 3 or len(b) < 3:
            return np.nan, len(a), len(b)
        _, p = mannwhitneyu(a, b, alternative='two-sided')
        return p, len(a), len(b)

    def _fmt_p(p):
            if np.isnan(p):
                return "n/a"
            star = " *" if p < 0.05 else "   "
            if p < 0.001:
                return f"{p:.2e}{star}"
            return f"{p:.3f}{star}"

    all_comparisons = [
        ("Baseline vs Decoder",    "Baseline",    "Decoder",     True),
        ("Baseline vs Suspicious", "Baseline",    "Suspicious",  False),
        ("Baseline vs Naive",      "Baseline",    "Naive",       False),
        ("Suspicious vs Naive",    "Suspicious",  "Naive",       False),
        ("Baseline vs Refit",      "Baseline",    "Refit",       True),
        ("Decoder vs Refit",       "Decoder",     "Refit",       True),
    ]

    sig_comparisons = [
        (label, pid_data[a], pid_data[b], paired)
        for label, a, b, paired in all_comparisons
        if a in pid_data and b in pid_data
    ]





    comp_label_w = 26
    p_col_w      = 18
    sig_header   = f"{'Comparison':<{comp_label_w}}  " + "  ".join(
        f"{h:^{p_col_w}}" for h in headers
    )
    sig_sep = "-" * len(sig_header)



    print(f"\n\nSignificance tests (* p < 0.05)")
    print(f"Paired: Wilcoxon signed-rank  |  Unpaired: Mann-Whitney U  |  Two-sided  |  No correction applied")
    print(sig_sep)
    print(sig_header)
    print(sig_sep)

    for label, dict_a, dict_b, paired in sig_comparisons:
        p_vals = []
        for metric in metric_cols:
            if paired:
                p, _ = _run_wilcoxon(dict_a, dict_b, metric)
            else:
                p, *_ = _run_mannwhitney(dict_a, dict_b, metric)
            p_vals.append(p)
        test_type = "(paired)" if paired else "(unpaired)"
        row = f"{label + ' ' + test_type:<{comp_label_w}}  " + "  ".join(
            f"{_fmt_p(p):^{p_col_w}}" for p in p_vals
        )
        print(row)

    print(sig_sep)
    print("Values: median [IQR]  |  IQR = [25th, 75th percentile]")




