import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch


from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
import matplotlib.patches as mpatches
from matplotlib.patches import PathPatch
from matplotlib.path import Path


# ============================================================
# Column indices
# ============================================================
IDX_CB_X = 136
IDX_CB_Y = 137
IDX_TARG_X = 138
IDX_TARG_Y = 139
IDX_TARG_R = 140

# ============================================================
# Plot settings
# ============================================================
CURSOR_RADIUS = 20
ARENA_CENTER = (960, 560)
ARENA_RADIUS = 550
X_LIMS = (350, 1550)
Y_LIMS = (1150, -50)
TARGET_RADIUS_PX = 40

outer = mpatches.Rectangle((X_LIMS[0], Y_LIMS[0]), 
                            X_LIMS[1] - X_LIMS[0], 
                            Y_LIMS[1] - Y_LIMS[0])
inner = Circle(ARENA_CENTER, ARENA_RADIUS)

plt.rcParams['axes.labelsize']  = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['axes.titlesize']  = 22
plt.rcParams['legend.fontsize'] = 20


def _get_metric_trace(targ, metric_key):
    """
    Try to extract (t_rel, values, ylabel) for a given metric from a target dict.

    Supports:
    - "distance" -> targ["distance_trace"]
    - any other key inside targ["distance_trace"] or targ directly, if it's
      a dict with "t_rel" and a value array of matching length.
    """
    if metric_key is None:
        return None

    if metric_key == "distance":
        trace = targ.get("distance_trace", {})
        t_rel = trace.get("t_rel", None)
        values = trace.get("distance", None)
        if t_rel is not None and values is not None and len(values) > 0:
            return np.asarray(t_rel), np.asarray(values), "Distance (px)"
        return None

    # Try top-level dict with t_rel key (e.g. a future "velocity_trace")
    candidate = targ.get(metric_key, None)
    if isinstance(candidate, dict):
        t_rel = candidate.get("t_rel", None)
        for vkey in ("values", metric_key.replace("_trace", ""), "value"):
            values = candidate.get(vkey, None)
            if t_rel is not None and values is not None and len(values) > 0:
                return np.asarray(t_rel), np.asarray(values), metric_key.replace("_", " ").title()

    return None


def plot_participant_trial_trajectories(
    participant_dict,
    trial_id,
    target_id=None,
    exclude_stuck=False,
    show_inside=True,
    figsize_per_row=(20, 4),
    show_metric="distance",
    metric_height_ratio=0.35,
    save_fig=None
):
    """
    Plot target/cursor trajectories from the hierarchical participant structure.

    Parameters
    ----------
    participant_dict : dict
        One participant's hierarchy dictionary.
    trial_id : int
        Trial number to plot.
    target_id : int or None, optional
        If given, plot only this target.
    exclude_stuck : bool, optional
        If True, exclude targets where target['flags']['stuck'] is True.
    show_inside : bool, optional
        If True, overlay green sections where the cursor is entirely inside the target.
    figsize_per_row : tuple, optional
        Base figure size per row for multi-target plotting.
    show_metric : str or None, optional
        Name of a metric to plot underneath each trajectory.
        Use "distance" for Euclidean distance (default), None to disable,
        or any other key that exists on the target (e.g. a future "velocity_trace").
    metric_height_ratio : float, optional
        Height of the metric subplot relative to the trajectory subplot.
    """

    participant_name = participant_dict.get("participant_id", "Unknown")

    trials = participant_dict.get("trials", [])
    trial = next((t for t in trials if t.get("trial_id") == trial_id), None)

    if trial is None:
        print(f"No trial with trial_id={trial_id} found for participant {participant_name}.")
        return

    targets = trial.get("targets", [])
    if len(targets) == 0:
        print(f"Trial {trial_id} has no targets.")
        return

    # Filter targets
    filtered_targets = []
    for targ in targets:
        this_target_id = targ.get("target_id", None)
        is_stuck = targ.get("flags", {}).get("stuck", False)
        if target_id is not None and this_target_id != target_id:
            continue
        if exclude_stuck and is_stuck:
            continue
        filtered_targets.append(targ)

    if len(filtered_targets) == 0:
        print(f"No targets left to plot in trial {trial_id}.")
        return

    # ------------------------------------------------------------
    # Layout: each target gets trajectory (top) + optional metric (bottom)
    # ------------------------------------------------------------
    metric_enabled = show_metric is not None
    rows_per_target = 2 if metric_enabled else 1

    if len(filtered_targets) == 1:
        cols = 1
        n_target_rows = 1
    else:
        cols = 5
        n_target_rows = int(np.ceil(len(filtered_targets) / cols))

    # Build a grid of rows_per_target * n_target_rows rows
    total_rows = n_target_rows * rows_per_target
    if metric_enabled:
        height_ratios = ([1.0, metric_height_ratio] * n_target_rows)
    else:
        height_ratios = [1.0] * n_target_rows

    fig_w = figsize_per_row[0] if cols > 1 else 7
    fig_h = figsize_per_row[1] * n_target_rows * (1 + (metric_height_ratio if metric_enabled else 0))
    if len(filtered_targets) == 1:
        fig_h = 7 + (3 if metric_enabled else 0)

    fig, axes = plt.subplots(
        total_rows, cols,
        figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": height_ratios},
        squeeze=False,
    )

    # ------------------------------------------------------------
    # Plot each target
    # ------------------------------------------------------------
    for i, targ in enumerate(filtered_targets):
        row_block = i // cols
        col = i % cols
        traj_row = row_block * rows_per_target
        metric_row = traj_row + 1 if metric_enabled else None

        ax = axes[traj_row, col]

        seg = targ.get("data", None)
        if seg is None or len(seg) == 0:
            ax.set_title(f"Target {targ.get('target_id', '?')} (no data)")
            ax.axis("off")
            if metric_enabled:
                axes[metric_row, col].axis("off")
            continue

        seg = np.asarray(seg)
        cursor_x = seg[:, IDX_CB_X]
        cursor_y = seg[:, IDX_CB_Y]
        target_x = seg[:, IDX_TARG_X]
        target_y = seg[:, IDX_TARG_Y]
        target_r = seg[:, IDX_TARG_R]

        dist = np.sqrt((target_x - cursor_x) ** 2 + (target_y - cursor_y) ** 2)
        inside_mask = (dist + CURSOR_RADIUS) <= target_r

        ax.plot(target_x, target_y, color="red", linewidth=2, label="Target")

        if show_inside and np.any(inside_mask):
            padded_inside = np.concatenate(([False], inside_mask, [False]))
            diff_inside = np.diff(padded_inside.astype(int))
            starts_in = np.where(diff_inside == 1)[0]
            ends_in = np.where(diff_inside == -1)[0]
            for j, (s_in, e_in) in enumerate(zip(starts_in, ends_in)):
                ax.plot(
                    target_x[s_in:e_in], target_y[s_in:e_in],
                    color="green", linewidth=3,
                    label="Inside" if (i == 0 and j == 0) else None,
                )

        ax.plot(cursor_x, cursor_y, color="blue", alpha=0.6, label="Cursor")

        ax.scatter(cursor_x[0], cursor_y[0], color="green", s=60, marker="o",
                   label="Cursor Start" if i == 0 else None, zorder=5)
        ax.scatter(cursor_x[-1], cursor_y[-1], color="magenta", s=60, marker="o",
                   label="Cursor End" if i == 0 else None, zorder=5)
        ax.scatter(target_x[0], target_y[0], color="cyan", s=60, marker="^",
                   edgecolors="black", linewidth=0.5,
                   label="Target Start" if i == 0 else None, zorder=5)
        ax.scatter(target_x[-1], target_y[-1], color="black", s=60, marker="v",
                   label="Target End" if i == 0 else None, zorder=5)

        arena_circle = plt.Circle(ARENA_CENTER, ARENA_RADIUS, fill=False, linewidth=1, alpha=0.8)
        ax.add_patch(arena_circle)

        ax.set_xlim(*X_LIMS)
        ax.set_ylim(*Y_LIMS)
        ax.set_box_aspect(1)

        stuck = targ.get("flags", {}).get("stuck", False)
        popped = targ.get("flags", {}).get("popped", None)
        title_bits = [f"Target {targ.get('target_id', '?')}"]
        if popped is True:
            title_bits.append("popped")
        if stuck:
            title_bits.append("stuck")
        ax.set_title(" | ".join(title_bits))

        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc="best", fontsize="small")

        # --------------------------------------------------------
        # Metric subplot underneath
        # --------------------------------------------------------
        if metric_enabled:
            mx = axes[metric_row, col]
            trace = _get_metric_trace(targ, show_metric)

            if trace is None:
                mx.text(0.5, 0.5, f"No '{show_metric}' trace",
                        ha="center", va="center", transform=mx.transAxes,
                        fontsize=9, color="gray")
                mx.set_xticks([])
                mx.set_yticks([])
            else:
                t_rel, values, ylabel = trace
                mx.plot(t_rel, values, color="black", lw=1.2)
                if show_metric == "distance":
                    mx.axhline(TARGET_RADIUS_PX, linestyle="--", linewidth=1,
                               color="red", alpha=0.7)
                    # mx.axhline(ARENA_RADIUS*2, linestyle="--", linewidth=1,
                    #            color="blue", alpha=0.7)
                mx.set_xlabel("Time (s)", fontsize=9)
                mx.set_ylabel(ylabel, fontsize=9)
                mx.grid(True, alpha=0.3)
                mx.set_xlim((0,5))
                mx.tick_params(labelsize=8)

    # Hide unused axes
    total_target_cells = n_target_rows * cols
    for idx in range(len(filtered_targets), total_target_cells):
        row_block = idx // cols
        col = idx % cols
        traj_row = row_block * rows_per_target
        axes[traj_row, col].axis("off")
        if metric_enabled:
            axes[traj_row + 1, col].axis("off")

    control_label = trial.get("control_label", "unknown")
    fig.suptitle(
        f"Participant {participant_name} | Trial {trial_id} ({control_label})",
        fontsize=16
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    if save_fig:
        plt.savefig(save_fig, dpi=300)
    plt.show()

def plot_single_trajectory(
    participant_dict,
    trial_id,
    target_id,
    title=None,
    show_metric=True,
    metric_height_ratio=0.35,
    save_fig=None
):
    participant_name = participant_dict.get("participant_id", "Unknown")

    trial = next((t for t in participant_dict.get("trials", [])
                  if t.get("trial_id") == trial_id), None)
    if trial is None:
        print(f"No trial with trial_id={trial_id} found for participant {participant_name}.")
        return

    targ = next((t for t in trial.get("targets", [])
                 if t.get("target_id") == target_id), None)
    if targ is None:
        print(f"No target with target_id={target_id} found in trial {trial_id}.")
        return

    seg = targ.get("data", None)
    if seg is None or len(seg) == 0:
        print(f"No data for target {target_id} in trial {trial_id}.")
        return

    seg      = np.asarray(seg)
    cursor_x = seg[:, IDX_CB_X]
    cursor_y = seg[:, IDX_CB_Y]
    target_x = seg[:, IDX_TARG_X]
    target_y = seg[:, IDX_TARG_Y]
    target_r = seg[:, IDX_TARG_R]

    dist        = np.sqrt((target_x - cursor_x)**2 + (target_y - cursor_y)**2)
    inside_mask = (dist + CURSOR_RADIUS) <= target_r

    # ── Figure layout ─────────────────────────────────────────────────────────
    # Arena diameter in data units
    arena_diameter = 2 * ARENA_RADIUS
    x_range = X_LIMS[1] - X_LIMS[0]
    y_range = Y_LIMS[1] - Y_LIMS[0]

    # Square size in inches for the trajectory plot
    fig_w = 6
    # Arena occupies arena_diameter/x_range of the figure width
    arena_frac = arena_diameter / x_range

    if show_metric:
        fig, (ax, mx) = plt.subplots(
            2, 1, figsize=(6.5, fig_w + fig_w * metric_height_ratio),
            gridspec_kw={"height_ratios": [1.0, metric_height_ratio]}
        )
    else:
        fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_w))

    legend_handles = {}

    # ── Arena: shade outside ──────────────────────────────────────────────────
    # Fill entire axes background grey, then paint white circle on top
    ax.set_facecolor((0.5, 0.5, 0.5, 0.2))
    white_circle = plt.Circle(ARENA_CENTER, ARENA_RADIUS,
                              color="white", zorder=0)
    ax.add_patch(white_circle)

    arena_circle = plt.Circle(ARENA_CENTER, ARENA_RADIUS,
                              fill=False, linewidth=1, alpha=0.8, zorder=1)
    ax.add_patch(arena_circle)

    # ── Target path ───────────────────────────────────────────────────────────
    h = ax.plot(target_x, target_y, color="red", linewidth=3, label="Target", zorder=2)
    legend_handles["Target"] = h[0]

    # ── Inside segments ───────────────────────────────────────────────────────
    if np.any(inside_mask):
        padded = np.concatenate(([False], inside_mask, [False]))
        diff   = np.diff(padded.astype(int))
        starts = np.where(diff == 1)[0]
        ends   = np.where(diff == -1)[0]
        for j, (s_in, e_in) in enumerate(zip(starts, ends)):
            h = ax.plot(target_x[s_in:e_in], target_y[s_in:e_in],
                        color="green", linewidth=3, label="Inside", zorder=3)
            legend_handles.setdefault("Inside", h[0])

    # ── Cursor path ───────────────────────────────────────────────────────────
    h = ax.plot(cursor_x, cursor_y, color="blue", alpha=0.6, label="Cursor", zorder=2, linewidth=2,)
    legend_handles["Cursor"] = h[0]

    h = ax.scatter(cursor_x[0], cursor_y[0], color="green", s=240,
                   marker="o", label="Cursor start", zorder=5)
    legend_handles["Cursor start"] = h

    h = ax.scatter(cursor_x[-1], cursor_y[-1], color="magenta", s=240,
                   marker="o", label="Cursor end", zorder=5)
    legend_handles["Cursor end"] = h

    h = ax.scatter(target_x[0], target_y[0], color="cyan", s=240,
                   marker="^", edgecolors="black", linewidth=0.5,
                   label="Target start", zorder=5)
    legend_handles["Target start"] = h

    h = ax.scatter(target_x[-1], target_y[-1], color="black", s=240,
                   marker="v", label="Target end", zorder=5)
    legend_handles["Target end"] = h

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax.set_xlim(*X_LIMS)
    ax.set_ylim(*Y_LIMS)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_box_aspect(1)

    stuck  = targ.get("flags", {}).get("stuck", False)
    popped = targ.get("flags", {}).get("popped", False)
    flags  = " | ".join(f for f, v in [("popped", popped), ("stuck", stuck)] if v)
    panel_title = title or f"Trial {trial_id} | Target {target_id}"
    # ax.set_title(panel_title + (f" | {flags}" if flags else ""))

    # Legend in 2 columns so it fits on 2 rows
# Legend in 3 columns sitting above the figure
    # fig.legend(
    #     legend_handles.values(), legend_handles.keys(),
    #     loc="upper center", ncol=3, fontsize=16,
    #     bbox_to_anchor=(0.5, 1.0),
    #     bbox_transform=fig.transFigure
    # )

    # ── Metric subplot ────────────────────────────────────────────────────────
    if show_metric:
        trace = _get_metric_trace(targ, "distance")
        if trace is None:
            mx.text(0.5, 0.5, "No distance trace", ha="center", va="center",
                    transform=mx.transAxes, fontsize=16, color="gray")
            mx.set_xticks([])
            mx.set_yticks([])
        else:
            t_rel, values, ylabel = trace
            mx.plot(t_rel, values, color="black", lw=1.2)
            mx.axhline(TARGET_RADIUS_PX, linestyle="--", linewidth=1,
                       color="red", alpha=1)
            mx.set_xlabel("Time from target onset (s)")
            mx.set_ylabel(ylabel)
            mx.grid(True, alpha=0.3)
            mx.set_xlim(0, 5)
            # mx.tick_params(labelsize=8)

        # Match metric plot width to arena width within the axes
        # by setting x margins so the plot area spans arena_frac of axes width
        margin = (1 - arena_frac) / 2
        mx.set_position([
            ax.get_position().x0 + margin * ax.get_position().width,
            mx.get_position().y0,
            ax.get_position().width * arena_frac,
            mx.get_position().height,
        ])

    control_label = trial.get("control_label", "unknown")
    # fig.suptitle(
    #     f"Participant {participant_name} | Trial {trial_id} ({control_label})",
    #     fontsize=16
    # )
    plt.tight_layout()

    # Re-apply metric position after tight_layout repositions axes
    if show_metric and trace is not None:
        traj_pos = ax.get_position()
        mx.set_position([
            traj_pos.x0 + margin * traj_pos.width,
            mx.get_position().y0,
            traj_pos.width * arena_frac,
            mx.get_position().height,
        ])

    if save_fig:
        plt.savefig(save_fig, dpi=300, bbox_inches="tight")
    plt.show()

    return fig, ax


def plot_trajectory_panel(
    participant_dict,
    trajectory_specs,
    show_metric=False,
    metric_height_ratio=0.35,
    save_fig=None
):
    """
    Plot multiple trajectories in a grid with a single shared legend.

    Parameters
    ----------
    participant_dict : dict
        One participant's hierarchy dictionary.
    trajectory_specs : list of dict
        Each dict has keys 'trial_id', 'target_id', and optionally 'title'.
        e.g. [{'trial_id': 5, 'target_id': 1, 'title': 'Baseline'},
              {'trial_id': 6, 'target_id': 1, 'title': 'Decoder'}]
    show_metric : bool, optional
        If True, plot the distance trace underneath each trajectory.
    metric_height_ratio : float, optional
        Height of the metric subplot relative to the trajectory subplot.
    save_fig : str or None, optional
        If given, save the figure to this path.
    """

    participant_name = participant_dict.get("participant_id", "Unknown")
    n = len(trajectory_specs)
    cols = 2
    n_rows = int(np.ceil(n / cols))
    rows_per_target = 2 if show_metric else 1
    total_rows = n_rows * rows_per_target

    height_ratios = ([1.0, metric_height_ratio] * n_rows) if show_metric else [1.0] * n_rows

    fig, axes = plt.subplots(
        total_rows, cols,
        figsize=(13, 1 + (5 + (3 if show_metric else 0)) * n_rows), #figsize=(13, 2.5 + (5.5 + (3 if show_metric else 0)) * n_rows),
        gridspec_kw={"height_ratios": height_ratios},
        squeeze=False
    )

    legend_handles = {}

    for i, spec in enumerate(trajectory_specs):
        trial_id = spec['trial_id']
        target_id = spec['target_id']
        custom_title = spec.get('title', None)

        row_block = i // cols
        col = i % cols
        traj_row = row_block * rows_per_target
        metric_row = traj_row + 1 if show_metric else None
        ax = axes[traj_row, col]

        # Fetch trial and target
        trial = next((t for t in participant_dict.get("trials", []) if t.get("trial_id") == trial_id), None)
        if trial is None:
            ax.set_title(f"Trial {trial_id} not found")
            ax.axis("off")
            continue

        targ = next((t for t in trial.get("targets", []) if t.get("target_id") == target_id), None)
        if targ is None:
            ax.set_title(f"Target {target_id} not found in trial {trial_id}")
            ax.axis("off")
            continue

        seg = targ.get("data", None)
        if seg is None or len(seg) == 0:
            ax.set_title(f"Target {target_id} (no data)")
            ax.axis("off")
            continue

        seg = np.asarray(seg)
        cursor_x = seg[:, IDX_CB_X]
        cursor_y = seg[:, IDX_CB_Y]
        target_x = seg[:, IDX_TARG_X]
        target_y = seg[:, IDX_TARG_Y]
        target_r = seg[:, IDX_TARG_R]

        dist = np.sqrt((target_x - cursor_x) ** 2 + (target_y - cursor_y) ** 2)
        inside_mask = (dist + CURSOR_RADIUS) <= target_r

        h, = ax.plot(target_x, target_y, color="red", linewidth=3, label="Target")
        legend_handles["Target"] = h

        if np.any(inside_mask):
            padded = np.concatenate(([False], inside_mask, [False]))
            diff = np.diff(padded.astype(int))
            starts_in = np.where(diff == 1)[0]
            ends_in = np.where(diff == -1)[0]
            for j, (s_in, e_in) in enumerate(zip(starts_in, ends_in)):
                h, = ax.plot(target_x[s_in:e_in], target_y[s_in:e_in],
                             color="green", linewidth=3, label="Inside\nTarget")
                legend_handles["Inside\nTarget"] = h

        h, = ax.plot(cursor_x, cursor_y, color="blue", alpha=1, linewidth=2, label="Cursor")
        legend_handles["Cursor"] = h

        h = ax.scatter(cursor_x[0], cursor_y[0], color="green", s=240, marker="o", label="Cursor\nstart", zorder=5)
        legend_handles["Cursor\nstart"] = h
        h = ax.scatter(cursor_x[-1], cursor_y[-1], color="magenta", s=240, marker="o", label="Cursor\nend", zorder=5)
        legend_handles["Cursor\nend"] = h
        h = ax.scatter(target_x[0], target_y[0], color="cyan", s=240, marker="^", edgecolors="black", linewidth=1, label="Target\nstart", zorder=5)
        legend_handles["Target\nstart"] = h
        h = ax.scatter(target_x[-1], target_y[-1], color="black", s=240, marker="v", label="Target \nnd", zorder=5)
        legend_handles["Target\nend"] = h

        arena_circle = plt.Circle(ARENA_CENTER, ARENA_RADIUS, fill=False, linewidth=1, alpha=0.8)
        ax.add_patch(arena_circle)



        # Combine outer rectangle and inner circle into a single path with a hole
        outer_path = outer.get_path().transformed(outer.get_transform())
        inner_path = inner.get_path().transformed(inner.get_transform())
        combined_path = Path.make_compound_path(outer_path, inner_path)
        patch = PathPatch(combined_path, facecolor='grey', alpha=0.2, edgecolor='none', zorder=0)
        ax.add_patch(patch)

        ax.set_xlim(*X_LIMS)
        ax.set_ylim(*Y_LIMS)
        ax.set_box_aspect(1)

        stuck = targ.get("flags", {}).get("stuck", False)
        popped = targ.get("flags", {}).get("popped", False)
        control_label = trial.get("control_label", "unknown")
        title_bits = [custom_title or f"Trial {trial_id} | Target {target_id} ({control_label})"]
        if popped:
            title_bits.append("popped")
        if stuck:
            title_bits.append("stuck")
        ax.set_title(" | ".join(title_bits))

        # Metric subplot
        if show_metric:
            mx = axes[metric_row, col]
            trace = _get_metric_trace(targ, "distance")
            if trace is None:
                mx.text(0.5, 0.5, "No distance trace", ha="center", va="center",
                        transform=mx.transAxes, fontsize=9, color="gray")
                mx.set_xticks([])
                mx.set_yticks([])
            else:
                t_rel, values, ylabel = trace
                mx.plot(t_rel, values, color="black", lw=2)
                mx.axhline(TARGET_RADIUS_PX, linestyle="--", linewidth=1, color="red", alpha=0.7)
                mx.set_xlabel("Time (s)", fontsize=9)
                mx.set_ylabel(ylabel, fontsize=9)
                mx.grid(True, alpha=0.3)
                mx.set_xlim((0, 5))
                mx.tick_params(labelsize=8)

    # Hide unused axes
    for i in range(n, n_rows * cols):
        row_block = i // cols
        col = i % cols
        traj_row = row_block * rows_per_target
        axes[traj_row, col].axis("off")
        if show_metric:
            axes[traj_row + 1, col].axis("off")

    n_rows_total = axes.shape[0]
    n_cols_total = axes.shape[1]

    for col in range(n_cols_total):
        # Hide x-axis on the top row of subplots
        axes[0, col].tick_params(axis="x", bottom=False, labelbottom=False)
        # axes[0, col].spines["bottom"].set_visible(False)

    for row in range(n_rows_total):
        # Hide y-axis on the rightmost column
        axes[row, -1].tick_params(axis="y", left=False, labelleft=False)
        # axes[row, -1].spines["left"].set_visible(False)

    # Single shared legend at the top
    # fig.legend(legend_handles.values(), legend_handles.keys(),
    #            loc='upper center', ncol=len(legend_handles)//1.7, bbox_to_anchor=(0.5, 1.01))

    # # fig.suptitle(f"Participant {participant_name}", fontsize=16, y=1.03)

    # fig.supylabel("Vertical Screen position (px)", fontsize=22)
    # plt.tight_layout(rect=[0, 0.03, 1, 0.94])

    fig.legend(legend_handles.values(), legend_handles.keys(),
               loc='upper center', ncol=1, bbox_to_anchor=(0.92, 0.6))

    # fig.suptitle(f"Participant {participant_name}", fontsize=16, y=1.03)

    fig.supylabel("Vertical Screen position (px)", fontsize=22)
    plt.tight_layout(rect=[0.03, 0.00, 0.83, 1])
    plt.subplots_adjust(hspace=0.02, wspace=0.08)
    # plt.subplots_adjust(hspace=-0.08)
    fig.supxlabel("Horizontal Screen position (px)", fontsize=22)

    if save_fig:
        plt.savefig(save_fig, dpi=150)
    plt.show()

    return fig, axes


def _compute_jitter(cursor_x, cursor_y, fs=120.0, cutoff=3.0):
    """
    High-pass filter cursor x/y, compute 2D RMS jitter magnitude and
    dominant jitter frequency via Welch PSD.

    Returns
    -------
    rms_px : float   – RMS of 2D high-passed residual in pixels
    peak_hz : float  – dominant frequency of jitter signal in Hz
    """
    nyq = fs / 2.0
    b, a = butter(4, cutoff / nyq, btype="high")

    hpf_x = filtfilt(b, a, cursor_x)
    hpf_y = filtfilt(b, a, cursor_y)

    # Combined 2D residual magnitude at each sample
    residual = np.sqrt(hpf_x**2 + hpf_y**2)

    rms_px = np.sqrt(np.mean(hpf_x**2 + hpf_y**2))

    # Welch PSD on the residual magnitude; nperseg capped to signal length
    nperseg = min(256, len(residual))
    freqs, psd = welch(residual, fs=fs, nperseg=nperseg)
    peak_hz = freqs[np.argmax(psd)]

    return rms_px, peak_hz




def plot_trajectory_row(
    participant_dict,
    trajectories_to_plot,
    show_metric=False,
    metric_height_ratio=0.35,
    save_fig=None
):
    """
    Plot exactly three trajectories side by side in a single row with a
    shared legend.

    Parameters
    ----------
    participant_dict : dict
        One participant's hierarchy dictionary.
    trajectory_specs : list of dict
        Exactly 3 dicts, each with keys 'trial_id', 'target_id', and
        optionally 'title'.
        e.g. [{'trial_id': 7, 'target_id': 1, 'title': 'Baseline'},
              {'trial_id': 6, 'target_id': 1, 'title': 'Decoder'},
              {'trial_id': 16, 'target_id': 1, 'title': 'Refit'}]
    show_metric : bool, optional
        If True, plot the distance trace underneath each trajectory.
    metric_height_ratio : float, optional
        Height of the metric subplot relative to the trajectory subplot.
    save_fig : str or None, optional
        If given, save the figure to this path.
    """
    if len(trajectories_to_plot) != 3:
        raise ValueError(f"Expected exactly 3 trajectories, got {len(trajectories_to_plot)}.")

    participant_name = participant_dict.get("participant_id", "Unknown")
    rows_per_col = 2 if show_metric else 1
    height_ratios = [1.0, metric_height_ratio] if show_metric else [1.0]

    fig, axes = plt.subplots(
        rows_per_col, 3,
        figsize=(15, 6.7 + (3 if show_metric else 0)),
        gridspec_kw={"height_ratios": height_ratios},
        squeeze=False,
    )

    legend_handles = {}

    for col, spec in enumerate(trajectories_to_plot):
        trial_id  = spec["trial_id"]
        target_id = spec["target_id"]
        custom_title = spec.get("title", None)

        ax = axes[0, col]

        # ── Fetch trial and target ────────────────────────────────────────
        trial = next(
            (t for t in participant_dict.get("trials", [])
             if t.get("trial_id") == trial_id), None
        )
        if trial is None:
            ax.set_title(f"Trial {trial_id} not found")
            ax.axis("off")
            continue

        targ = next(
            (t for t in trial.get("targets", [])
             if t.get("target_id") == target_id), None
        )
        if targ is None:
            ax.set_title(f"Target {target_id} not found in trial {trial_id}")
            ax.axis("off")
            continue

        seg = targ.get("data", None)
        if seg is None or len(seg) == 0:
            ax.set_title(f"Target {target_id} (no data)")
            ax.axis("off")
            continue

        seg      = np.asarray(seg)
        cursor_x = seg[:, IDX_CB_X]
        cursor_y = seg[:, IDX_CB_Y]
        target_x = seg[:, IDX_TARG_X]
        target_y = seg[:, IDX_TARG_Y]
        target_r = seg[:, IDX_TARG_R]

        dist        = np.sqrt((target_x - cursor_x) ** 2 + (target_y - cursor_y) ** 2)
        inside_mask = (dist + CURSOR_RADIUS) <= target_r

        # ── Trajectories ──────────────────────────────────────────────────
        h, = ax.plot(target_x, target_y, color="red", linewidth=3, label="Target")
        legend_handles["Target"] = h

        if np.any(inside_mask):
            padded = np.concatenate(([False], inside_mask, [False]))
            diff   = np.diff(padded.astype(int))
            starts_in = np.where(diff ==  1)[0]
            ends_in   = np.where(diff == -1)[0]
            for s_in, e_in in zip(starts_in, ends_in):
                h, = ax.plot(target_x[s_in:e_in], target_y[s_in:e_in],
                             color="green", linewidth=3, label="Inside Target")
                legend_handles["Inside Target"] = h

        h, = ax.plot(cursor_x, cursor_y, color="blue", linewidth=2, label="Cursor")
        legend_handles["Cursor"] = h

        h = ax.scatter(cursor_x[0],  cursor_y[0],  color="green",   s=240, marker="o",
                       label="Cursor start", zorder=5)
        legend_handles["Cursor start"] = h
        h = ax.scatter(cursor_x[-1], cursor_y[-1], color="magenta", s=240, marker="o",
                       label="Cursor end", zorder=5)
        legend_handles["Cursor end"] = h
        h = ax.scatter(target_x[0],  target_y[0],  color="cyan",    s=240, marker="^",
                       edgecolors="black", linewidth=1, label="Target start", zorder=5)
        legend_handles["Target start"] = h
        h = ax.scatter(target_x[-1], target_y[-1], color="black",   s=240, marker="v",
                       label="Target end", zorder=5)
        legend_handles["Target end"] = h

        # ── Arena ─────────────────────────────────────────────────────────
        arena_circle = plt.Circle(ARENA_CENTER, ARENA_RADIUS, fill=False,
                                  linewidth=1, alpha=0.8)
        ax.add_patch(arena_circle)

        outer_path   = outer.get_path().transformed(outer.get_transform())
        inner_path   = inner.get_path().transformed(inner.get_transform())
        combined_path = Path.make_compound_path(outer_path, inner_path)
        patch = PathPatch(combined_path, facecolor="grey", alpha=0.2,
                          edgecolor="none", zorder=0)
        ax.add_patch(patch)

        ax.set_xlim(*X_LIMS)
        ax.set_ylim(*Y_LIMS)
        ax.set_box_aspect(1)

        # ── Title ─────────────────────────────────────────────────────────
        control_label = trial.get("control_label", "unknown")
        title_bits    = [custom_title or f"Trial {trial_id} | Target {target_id} ({control_label})"]
        # if targ.get("flags", {}).get("popped", False):
        #     title_bits.append("popped")
        # if targ.get("flags", {}).get("stuck",  False):
        #     title_bits.append("stuck")
        ax.set_title(" | ".join(title_bits))

        # ── Optional metric subplot ───────────────────────────────────────
        if show_metric:
            mx    = axes[1, col]
            trace = _get_metric_trace(targ, "distance")
            if trace is None:
                mx.text(0.5, 0.5, "No distance trace", ha="center", va="center",
                        transform=mx.transAxes, fontsize=9, color="gray")
                mx.set_xticks([])
                mx.set_yticks([])
            else:
                t_rel, values, ylabel = trace
                mx.plot(t_rel, values, color="black", lw=2)
                mx.axhline(TARGET_RADIUS_PX, linestyle="--", linewidth=1,
                           color="red", alpha=0.7)
                mx.set_xlabel("Time (s)", fontsize=9)
                mx.set_ylabel(ylabel, fontsize=9)
                mx.grid(True, alpha=0.3)
                mx.set_xlim(0, 5)
                # mx.tick_params(labelsize=8)


        # ── Jitter annotation ─────────────────────────────────────────────
        rms_px, peak_hz = _compute_jitter(cursor_x, cursor_y)
        ax.text(
            0.5, -0.15,
            f"Jitter — RMS: {rms_px:.1f} px",#  |  {peak_hz:.1f} Hz",
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=20, color="dimgray",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.6)
        )

    # ── Shared legend ─────────────────────────────────────────────────────
    fig.legend(
        legend_handles.values(), legend_handles.keys(),
        loc="upper center", ncol=4,
        bbox_to_anchor=(0.5, 1.01),
    )

    fig.supylabel("Vertical screen position (px)", fontsize=20)
    fig.supxlabel("Horizontal screen position (px)", fontsize=20)
    # fig.suptitle(f"Participant {participant_name}", fontsize=14, y=1.05)


    plt.tight_layout()
    # plt.subplots_adjust(left=0.08)
    # if show_metric:
    #     plt.subplots_adjust(hspace=0.15)

    if save_fig:
        plt.savefig(save_fig, dpi=500, bbox_inches="tight")

    plt.show()

    return fig, axes