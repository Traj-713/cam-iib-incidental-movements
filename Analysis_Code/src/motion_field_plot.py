

import joblib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata
import sys




plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20

# print(plt.rcParams.keys())
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['legend.fontsize'] = 20

# # Raw positions
# IDX_CB_X = 136 
# IDX_CB_Y = 137

# Displayed positions
IDX_CB_X = 134
IDX_CB_Y = 135

IDX_TARG_X = 138
IDX_TARG_Y = 139
cursorRADIUS = 20

BASELINE_TRIALS = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15]
DECODER_TRIALS = [6, 8, 10, 12, 14]
REFIT_TRIALS = [16]


# ============================================================
# Constants
# ============================================================
CENTRE = (960, 560)
RADIUS = 550
cursorRADIUS = 20




# ============================================================
# Trial collectors
# ============================================================

def _get_selected_trials(trials):
    if trials == "decoder":
        return DECODER_TRIALS
    elif trials == "baseline":
        return BASELINE_TRIALS
    elif trials == "refit":
        return REFIT_TRIALS
    else:
        raise ValueError(f"Unknown trials label: {trials!r}.")


def collect_full_trials(dataset, trials="decoder", participant_filter=None):
    """
    Returns full trial data as one continuous segment per trial.
    No stuck removal.

    Returns
    -------
    segments : list of np.ndarray, each (n_samples, n_cols)
    """

    participants = dataset
    selected_trials = _get_selected_trials(trials)
    segments = []

    for participant_obj in participants.values():
        for trial in participant_obj["trials"]:
            if trial["trial_id"] not in selected_trials:
                continue
            segments.append(trial["data"])

    return segments


def collect_intertarget_only(
    dataset,
    trials="decoder",
    exclude_stuck=True,
    participant_filter=None,
):
    """
    Returns only inter-target gap segments.
    Gaps before first target and after last target excluded.

    exclude_stuck : drops gaps immediately before and after stuck targets.
    """

    participants = dataset                   # CHANG FILTER HERE FOR NAIVE OR SUS
    selected_trials = _get_selected_trials(trials)
    segments = []

    for participant_obj in participants.values():
        for trial in participant_obj["trials"]:
            if trial["trial_id"] not in selected_trials:
                continue

            targets = trial["targets"]
            if len(targets) < 2:
                continue

            n_gaps = len(targets) - 1
            drop_gaps = set()

            if exclude_stuck:
                for i, target in enumerate(targets):
                    if target["flags"]["stuck"]:
                        if i > 0:
                            drop_gaps.add(i - 1)
                        if i < n_gaps:
                            drop_gaps.add(i)

            for gap_idx in range(n_gaps):
                if gap_idx in drop_gaps:
                    continue

                gap_start = targets[gap_idx]["end_idx_trial"] + 1
                gap_end   = targets[gap_idx + 1]["start_idx_trial"]

                if gap_end <= gap_start:
                    continue

                segment = trial["data"][gap_start:gap_end]
                if len(segment) > 0:
                    segments.append(segment)

    return segments


def collect_segmented_trials(
    dataset,
    trials="decoder",
    participant_filter=None,
):
    """
    Splits each trial into alternating intertarget/target segments.
    Stuck target segments and adjacent intertarget periods are removed.
    Gaps before first target and after last target excluded.
    """


    participants = dataset
    selected_trials = _get_selected_trials(trials)
    segments = []

    for participant_obj in participants.values():
        for trial in participant_obj["trials"]:
            if trial["trial_id"] not in selected_trials:
                continue

            targets = trial["targets"]
            if len(targets) == 0:
                continue

            n_targets = len(targets)
            n_gaps    = n_targets - 1

            drop_gaps = set()
            for i, target in enumerate(targets):
                if target["flags"]["stuck"]:
                    if i > 0:
                        drop_gaps.add(i - 1)
                    if i < n_gaps:
                        drop_gaps.add(i)

            stuck_targets = {i for i, t in enumerate(targets) if t["flags"]["stuck"]}

            for i, target in enumerate(targets):
                if i > 0 and (i - 1) not in drop_gaps:
                    gap_start = targets[i - 1]["end_idx_trial"] + 1
                    gap_end   = target["start_idx_trial"]
                    if gap_end > gap_start:
                        segment = trial["data"][gap_start:gap_end]
                        if len(segment) > 0:
                            segments.append(segment)

                if i not in stuck_targets:
                    segment = trial["data"][
                        target["start_idx_trial"]:target["end_idx_trial"] + 1
                    ]
                    if len(segment) > 0:
                        segments.append(segment)

    return segments


# ============================================================
# Core: compute vector field from list of segments
# ============================================================
def compute_vector_field(segments, number_of_grids, mode='velocity', fs=120.0):
    """
    Bins cursor positions across all segments and computes MEDIAN velocity
    or acceleration vector per cell. Gradients computed per segment to
    avoid boundary artefacts. Empty cells filled via griddata interpolation.

    Parameters
    ----------
    segments        : list of np.ndarray, each (n_samples, n_cols)
    number_of_grids : int
    mode            : 'velocity' or 'acceleration'
    fs              : sampling rate Hz

    Returns
    -------
    U, V            : (G, G) median x and y vector components
    x_centres       : (G,) x bin centres
    y_centres       : (G,) y bin centres
    x_edges         : (G+1,) x edges
    y_edges         : (G+1,) y edges
    """
    from collections import defaultdict

    G = int(number_of_grids)
    x_edges   = np.linspace(CENTRE[0] - RADIUS, CENTRE[0] + RADIUS, G + 1)
    y_edges   = np.linspace(CENTRE[1] - RADIUS, CENTRE[1] + RADIUS, G + 1)
    x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])

    bin_u = defaultdict(list)
    bin_v = defaultdict(list)

    dt = 1.0 / fs

    for seg in segments:
        if len(seg) < 3:
            continue

        cx = seg[:, IDX_CB_X].astype(float)
        cy = seg[:, IDX_CB_Y].astype(float)

        vx = np.gradient(cx, dt)
        vy = np.gradient(cy, dt)

        if mode == 'acceleration':
            vx = np.gradient(vx, dt)
            vy = np.gradient(vy, dt)

        xi = np.digitize(cx, x_edges) - 1
        yi = np.digitize(cy, y_edges) - 1
        valid = (
            (xi >= 0) & (xi < G) &
            (yi >= 0) & (yi < G) &
            ~np.isnan(vx) & ~np.isnan(vy)
        )

        for yi_, xi_, ux_, uy_ in zip(yi[valid], xi[valid], vx[valid], vy[valid]):
            bin_u[(int(yi_), int(xi_))].append(ux_)
            bin_v[(int(yi_), int(xi_))].append(uy_)

    # --- Median aggregation ---
    U_raw = np.full((G, G), np.nan)
    V_raw = np.full((G, G), np.nan)

    for (yi_, xi_), vals in bin_u.items():
        U_raw[yi_, xi_] = np.median(vals)
    for (yi_, xi_), vals in bin_v.items():
        V_raw[yi_, xi_] = np.median(vals)

    # --- Interpolate empty cells ---
    XX, YY     = np.meshgrid(x_centres, y_centres)
    known_mask = ~np.isnan(U_raw)

    U = griddata(
        points=np.column_stack([XX[known_mask], YY[known_mask]]),
        values=U_raw[known_mask],
        xi=(XX, YY),
        method='linear',
        fill_value=0.0,
    )
    V = griddata(
        points=np.column_stack([XX[known_mask], YY[known_mask]]),
        values=V_raw[known_mask],
        xi=(XX, YY),
        method='linear',
        fill_value=0.0,
    )

    return U, V, x_centres, y_centres, x_edges, y_edges
# ============================================================
# Smoothing
# ============================================================

def smooth_field(U, V, blur_type='gaussian', sigma=1.5):
    """
    blur_type : 'gaussian', 'uniform', or None
    sigma     : smoothing strength
    """
    if blur_type is None:
        return U, V

    if blur_type == 'gaussian':
        U_s = gaussian_filter(U, sigma=sigma)
        V_s = gaussian_filter(V, sigma=sigma)

    elif blur_type == 'uniform':
        from scipy.ndimage import uniform_filter
        size = int(sigma * 2 + 1)
        U_s  = uniform_filter(U, size=size)
        V_s  = uniform_filter(V, size=size)

    else:
        raise ValueError(f"Unknown blur_type: {blur_type!r}.")

    return U_s, V_s


# ============================================================
# Helpers
# ============================================================

def _mask_outside_arena(U, V, x_centres, y_centres):
    XX, YY   = np.meshgrid(x_centres, y_centres)
    outside  = (XX - CENTRE[0])**2 + (YY - CENTRE[1])**2 > RADIUS**2
    U_m, V_m = U.copy(), V.copy()
    U_m[outside] = 0.0
    V_m[outside] = 0.0
    return U_m, V_m

def _add_arena_overlay(ax):
    # Light grey fill inside arena
    # grey_fill = plt.Circle(CENTRE, RADIUS, color='black', alpha=1, zorder=0)
    # ax.add_patch(grey_fill)

    theta        = np.linspace(0, 2 * np.pi, 300)
    circle_verts = np.column_stack([
        CENTRE[0] + RADIUS * np.cos(theta),
        CENTRE[1] + RADIUS * np.sin(theta),
    ])
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    box_verts  = np.array([
        [xlim[0], ylim[0]],
        [xlim[1], ylim[0]],
        [xlim[1], ylim[1]],
        [xlim[0], ylim[1]],
        [xlim[0], ylim[0]],
    ])
    verts = np.concatenate([box_verts, circle_verts[::-1], [circle_verts[-1]]])
    codes = (
        [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY] +
        [Path.MOVETO] + [Path.LINETO] * (len(circle_verts) - 1) + [Path.CLOSEPOLY]
    )
    outside_patch = PathPatch(
        Path(verts, codes), color='gray', alpha=0.3, zorder=4, linewidth=0
    )
    ax.add_patch(outside_patch)
    border = plt.Circle(CENTRE, RADIUS, fill=False, edgecolor='black', linewidth=1.5, zorder=5)
    ax.add_patch(border)


# ============================================================
# Main plot function
# ============================================================
def plot_forcefield(
    dataset,
    raw_cursor_position=False,
    number_of_grids=40,
    quiver_grids=15,
    mode='velocity',
    plot_type='stream',
    blur_type='gaussian',
    sigma=1.5,
    fs=120.0,
    collector='full',
    trials='decoder',
    participant_filter=None,
    show_divergence=True,
    divergence_alpha=0.4,
    divergence_clim=None,
    save_path=None,
):
        
    if raw_cursor_position:
        IDX_CB_X = 136 
        IDX_CB_Y = 137
        print(IDX_CB_X)

    # print(IDX_CB_X)


    conditions = {
        'Baseline': 'baseline',
        'Decoder':  'decoder',
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    fig.subplots_adjust(right=0.82, wspace=0.15)

    div_im = None

    for ax, (label, trial_key) in zip(axes, conditions.items()):

        # --- Collect segments ---
        if collector == 'full':
            segments = collect_full_trials(
                dataset, trials=trial_key,
                participant_filter=participant_filter,
            )
        elif collector == 'intertarget':
            segments = collect_intertarget_only(
                dataset, trials=trial_key, exclude_stuck=True,
                participant_filter=participant_filter,
            )
        elif collector == 'segmented':
            segments = collect_segmented_trials(
                dataset, trials=trial_key,
                participant_filter=participant_filter,
            )
        else:
            raise ValueError(f"Unknown collector: {collector!r}.")

        # --- Fine grid for divergence and streamplot ---
        U_fine, V_fine, x_centres_fine, y_centres_fine, x_edges, y_edges = compute_vector_field(
            segments, number_of_grids=number_of_grids, mode=mode, fs=fs,
        )
        U_fine, V_fine = smooth_field(U_fine, V_fine, blur_type=blur_type, sigma=sigma)
        U_fine, V_fine = _mask_outside_arena(U_fine, V_fine, x_centres_fine, y_centres_fine)

        # --- Divergence underlay ---
        if show_divergence:
            dU_dx = np.gradient(U_fine, axis=1)
            dV_dy = np.gradient(V_fine, axis=0)
            div   = dU_dx + dV_dy

            XX_div, YY_div = np.meshgrid(x_centres_fine, y_centres_fine)
            outside = (XX_div - CENTRE[0])**2 + (YY_div - CENTRE[1])**2 > RADIUS**2
            div[outside] = np.nan

            if divergence_clim is None:
                abs_max = np.nanpercentile(np.abs(div), 95)
                d_vmin, d_vmax = -abs_max, abs_max
            else:
                d_vmin, d_vmax = divergence_clim

            extent = [x_edges[0], x_edges[-1], y_edges[-1], y_edges[0]]
            div_im = ax.imshow(
                div,
                origin='upper',
                extent=extent,
                cmap='bwr', #'RdBu_r'
                vmin=d_vmin,
                vmax=d_vmax,
                alpha=divergence_alpha,
                aspect='equal',
                zorder=1,
            )

        # --- Flow overlay ---
        if plot_type == 'stream':
            speed_fine = np.sqrt(U_fine**2 + V_fine**2)

            # ---- CLIPPING LOGIC START ----
            # Clips speed at 95th percentile before normalising to suppress outlier
            # influence on linewidth. Remove/adjust percentile to taste.
            speed_clipped = np.clip(speed_fine, 0, np.nanpercentile(speed_fine, 80))
            speed_norm    = speed_clipped / speed_clipped.max() if speed_clipped.max() > 0 else speed_clipped
            # ---- CLIPPING LOGIC END ----

            # To remove clipping, replace the two lines above with:
            # speed_norm = speed_fine / speed_fine.max() if speed_fine.max() > 0 else speed_fine

            lw = 0.5 + 2.5 * speed_norm

            ax.streamplot(
                x_centres_fine, y_centres_fine, U_fine, V_fine,
                color='black',
                linewidth=lw,
                density=0.8,
                arrowsize=1.5,
                zorder=3,
            )

        elif plot_type == 'quiver':
            # Coarse grid for arrows
            U_coarse, V_coarse, x_centres_coarse, y_centres_coarse, _, _ = compute_vector_field(
                segments, number_of_grids=quiver_grids, mode=mode, fs=fs,
            )
            U_coarse, V_coarse = smooth_field(U_coarse, V_coarse, blur_type=blur_type, sigma=sigma)
            U_coarse, V_coarse = _mask_outside_arena(U_coarse, V_coarse, x_centres_coarse, y_centres_coarse)

            XX_c, YY_c    = np.meshgrid(x_centres_coarse, y_centres_coarse)
            speed_coarse  = np.sqrt(U_coarse**2 + V_coarse**2)

            with np.errstate(invalid='ignore', divide='ignore'):
                U_norm = np.where(speed_coarse > 0, U_coarse / speed_coarse, 0.0)
                V_norm = np.where(speed_coarse > 0, V_coarse / speed_coarse, 0.0)

            ax.quiver(
                XX_c, YY_c, U_coarse, V_coarse,
                color='black',
                scale=1500,          # reduce from 25 for longer arrows
                scale_units='width',
                width=0.005,       # increase from 0.004 for thicker shafts
                headwidth=4,       # arrow head width relative to shaft
                headlength=5,      # arrow head length
                headaxislength=4,  # where head meets shaft
                alpha=0.9,
                zorder=3,
            )

        ax.set_xlim(x_edges[0],  x_edges[-1])
        ax.set_ylim(y_edges[0],  y_edges[-1])
        ax.set_aspect('equal')
        ax.set_title(label, fontsize=20)
        ax.set_xlabel("x (px)")

        _add_arena_overlay(ax)
        # ax.plot(*CENTRE, 'w+', markersize=10, markeredgewidth=2, zorder=6)

    axes[0].set_ylabel("y (px)")

    # --- Single divergence colorbar, fixed position ---
    if show_divergence and div_im is not None:
        cbar_ax = fig.add_axes([0.85, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(div_im, cax=cbar_ax)
        cbar.set_label('Divergence', fontsize=20)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
