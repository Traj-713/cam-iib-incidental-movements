import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from collections import defaultdict

plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20

# print(plt.rcParams.keys())
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['legend.fontsize'] = 20

vmin_occ, vmax_occ = 0, 100          
vmin_mde, vmax_mde = 25, 300


# ============================================================
# Constants
# ============================================================
CENTRE = (960, 560)
RADIUS = 550
# number_of_grids = 100 

# uses raw cursor positions
IDX_CB_X = 136
IDX_CB_Y = 137
IDX_TARG_X = 138
IDX_TARG_Y = 139
cursorRADIUS = 20


baseline_trials = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15]
decoder_trials = [6, 8, 10, 12, 14]
refit_trials = [16]



def collect_trajectories_from_hierarchy(participant_obj, trials="decoder", exclude_stuck=True):
    """
    Concatenate cursor/target samples from selected trials in the hierarchical structure.
    """
    cursor_x_all = []
    cursor_y_all = []
    target_x_all = []
    target_y_all = []

    if trials == "decoder":
        selected_trials = decoder_trials
    elif trials == "baseline":
        selected_trials = baseline_trials
    elif trials == "refit":
        selected_trials = refit_trials


    for trial in participant_obj["trials"]:
        if trial["trial_id"] not in selected_trials:
            continue

        for target in trial["targets"]:
            if exclude_stuck and target["flags"]["stuck"]:
                # print("STUCK")
                continue

            target_data = target["data"]

            cursor_x_all.append(target_data[:, IDX_CB_X])
            cursor_y_all.append(target_data[:, IDX_CB_Y])
            target_x_all.append(target_data[:, IDX_TARG_X])
            target_y_all.append(target_data[:, IDX_TARG_Y])

    if len(cursor_x_all) == 0:
        raise ValueError("No samples found for the selected trials.")

    return (
        np.concatenate(cursor_x_all),
        np.concatenate(cursor_y_all),
        np.concatenate(target_x_all),
        np.concatenate(target_y_all),
    )


def collect_trajectories_from_dataset(master_obj, trials="decoder", exclude_stuck=True):

    cursor_x_all = []
    cursor_y_all = []
    target_x_all = []
    target_y_all = []


    for participant_id in master_obj:
        cursor_x, cursor_y, target_x, target_y = collect_trajectories_from_hierarchy(participant_obj=master_obj[participant_id], trials=trials, exclude_stuck=exclude_stuck)

        cursor_x_all.append(cursor_x)
        cursor_y_all.append(cursor_y)
        target_x_all.append(target_x)
        target_y_all.append(target_y)
    
    return (
        np.concatenate(cursor_x_all),
        np.concatenate(cursor_y_all),
        np.concatenate(target_x_all),
        np.concatenate(target_y_all),
    )



def rmse_grid_by_target(cursor_x, target_x, cursor_y, target_y,
                       CENTRE, RADIUS, number_of_grids,
                       return_counts=True):
    """
    Computes median distance error (MDE) between cursor and target.

    Target MDE:
        binned by target position.

    Cursor MDE:
        error computed using projected cursor position (clamped to arena edge);
        sample assigned to bin by projected cursor position (clamped to
        RADIUS - cursorRADIUS so cursor centre stays inside arena).
    """

    cursor_x = np.asarray(cursor_x, dtype=float).ravel()
    cursor_y = np.asarray(cursor_y, dtype=float).ravel()
    target_x = np.asarray(target_x, dtype=float).ravel()
    target_y = np.asarray(target_y, dtype=float).ravel()

    N = len(cursor_x)
    if not (len(cursor_y) == len(target_x) == len(target_y) == N):
        raise ValueError("All inputs must have the same length.")

    valid = (
        ~np.isnan(target_x) &
        ~np.isnan(target_y) &
        ~np.isnan(cursor_x) &
        ~np.isnan(cursor_y)
    )
    cursor_x = cursor_x[valid]
    cursor_y = cursor_y[valid]
    target_x = target_x[valid]
    target_y = target_y[valid]

    G = int(number_of_grids)
    x_edges = np.linspace(CENTRE[0] - RADIUS, CENTRE[0] + RADIUS, G + 1)
    y_edges = np.linspace(CENTRE[1] - RADIUS, CENTRE[1] + RADIUS, G + 1)

    # ── Project cursor to arena edge before computing error ──────────────────
    dx = cursor_x - CENTRE[0]
    dy = cursor_y - CENTRE[1]
    dist_from_centre = np.sqrt(dx**2 + dy**2)

    proj_cursor_x_err = cursor_x.copy()
    proj_cursor_y_err = cursor_y.copy()
    # outside_err = dist_from_centre > RADIUS
    # proj_cursor_x_err[outside_err] = CENTRE[0] + RADIUS * dx[outside_err] / dist_from_centre[outside_err]
    # proj_cursor_y_err[outside_err] = CENTRE[1] + RADIUS * dy[outside_err] / dist_from_centre[outside_err]

    dist_to_target = np.sqrt((proj_cursor_x_err - target_x)**2 + (proj_cursor_y_err - target_y)**2)
    err = np.maximum(dist_to_target - 40, 0)

    # ── Bin indices ──────────────────────────────────────────────────────────

    # Target binning
    xi_t = np.digitize(target_x, x_edges) - 1
    yi_t = np.digitize(target_y, y_edges) - 1
    valid_t = (xi_t >= 0) & (xi_t < G) & (yi_t >= 0) & (yi_t < G)
    xi_t, yi_t, err_t = xi_t[valid_t], yi_t[valid_t], err[valid_t]

    # Cursor binning — project to RADIUS - cursorRADIUS for bin assignment
    proj_cursor_x = cursor_x.copy()
    proj_cursor_y = cursor_y.copy()
    outside_bin = dist_from_centre > (RADIUS - cursorRADIUS)
    proj_cursor_x[outside_bin] = CENTRE[0] + (RADIUS - cursorRADIUS) * dx[outside_bin] / dist_from_centre[outside_bin]
    proj_cursor_y[outside_bin] = CENTRE[1] + (RADIUS - cursorRADIUS) * dy[outside_bin] / dist_from_centre[outside_bin]

    xi_c = np.digitize(proj_cursor_x, x_edges) - 1
    yi_c = np.digitize(proj_cursor_y, y_edges) - 1
    valid_c = (xi_c >= 0) & (xi_c < G) & (yi_c >= 0) & (yi_c < G)
    xi_c, yi_c, err_c = xi_c[valid_c], yi_c[valid_c], err[valid_c]

    # ── Accumulate per-bin error lists then take median ──────────────────────

    # Target grid
    bin_errors_target = defaultdict(list)
    for yi, xi, e in zip(yi_t, xi_t, err_t):
        bin_errors_target[(yi, xi)].append(e)

    mde_grid_target = np.full((G, G), np.nan)
    cnt_grid_target = np.zeros((G, G), dtype=int)
    for (yi, xi), errs in bin_errors_target.items():
        mde_grid_target[yi, xi] = np.mean(errs)
        cnt_grid_target[yi, xi] = len(errs)

    # Cursor grid
    bin_errors_cursor = defaultdict(list)
    for yi, xi, e in zip(yi_c, xi_c, err_c):
        bin_errors_cursor[(yi, xi)].append(e)

    mde_grid_cursor = np.full((G, G), np.nan)
    cnt_grid_cursor = np.zeros((G, G), dtype=int)
    for (yi, xi), errs in bin_errors_cursor.items():
        mde_grid_cursor[yi, xi] = np.mean(errs)
        cnt_grid_cursor[yi, xi] = len(errs)

    if return_counts:
        return mde_grid_target, cnt_grid_target, mde_grid_cursor, cnt_grid_cursor, x_edges, y_edges

    return mde_grid_target, mde_grid_cursor, x_edges, y_edges



def plot_4panel_heatmaps(
    target_rmse_grid,
    target_heatmap,
    cursor_rmse_grid,
    cursor_heatmap,
    x_edges,
    y_edges,
    log_occupancy=True,
    cmap="jet",
    figure_name=None,
    decoder=False,
    norm=None,
):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True, sharey=True)

    # extent = [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]]
    extent = [x_edges[0], x_edges[-1], y_edges[-1], y_edges[0]]

    im0 = axes[1, 1].imshow(
        target_rmse_grid,
        origin="upper",
        aspect="equal",
        extent=extent,
        cmap=cmap,
        # interpolation='bilinear',
        norm=norm,
        zorder=1,
    )
    axes[1, 1].set_title("Target MDE (px)")

    occ_t = target_heatmap.astype(float)
    occ_t[occ_t == 0] = np.nan
    if log_occupancy:
        occ_t = np.log10(occ_t)

    im1 = axes[1, 0].imshow(
        occ_t,
        origin="upper",
        aspect="equal",
        extent=extent,
        cmap=cmap,
        # interpolation='bilinear',
        zorder=1,
    )
    axes[1, 0].set_title("Target occupancy")

    im2 = axes[0, 1].imshow(
        cursor_rmse_grid,
        origin="upper",
        aspect="equal",
        extent=extent,
        cmap=cmap,
        # interpolation='bilinear',
        norm=norm,
        zorder=1,
    )
    axes[0, 1].set_title("Cursor MDE (px)")

    occ_c = cursor_heatmap.astype(float)
    occ_c[occ_c == 0] = np.nan
    if log_occupancy:
        # occ_c[occ_c == 0] = np.nan
        occ_c = np.log10(occ_c)

    im3 = axes[0, 0].imshow(
        occ_c,
        origin="upper",
        aspect="equal",
        extent=extent,
        cmap=cmap,
        # interpolation='bilinear',
        zorder=1,
    )
    axes[0, 0].set_title("Cursor occupancy")

    # MDE colorbars — use boundary ticks from norm if provided, else default
    cbar0 = fig.colorbar(im0, ax=axes[1, 1], fraction=0.046)
    cbar0.set_label("MDE (px)")
    im0.set_clim(vmin_mde, vmax_mde)
    # if norm is not None:
    #     cbar0.set_ticks(norm.boundaries)

    cbar2 = fig.colorbar(im2, ax=axes[0, 1], fraction=0.046)
    cbar2.set_label("MDE (px)")
    im2.set_clim(vmin_mde, vmax_mde)
    # if norm is not None:
    #     cbar2.set_ticks(norm.boundaries)

    # Occupancy colorbars
    cbar1 = fig.colorbar(im1, ax=axes[1, 0], fraction=0.046)
    cbar1.set_label("log(samples)" if log_occupancy else "samples")
    cbar1.ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    # cbar1.ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    # im1.set_clim(vmin_occ, vmax_occ)

    cbar3 = fig.colorbar(im3, ax=axes[0, 0], fraction=0.046)
    cbar3.set_label("log(samples)" if log_occupancy else "samples")
    cbar3.ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))
    # cbar3.ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    if decoder:
        im3.set_clim(vmin_occ, vmax_occ)

    for ax in axes[:, 0]:
        ax.set_ylabel("y (px)")
    for ax in axes[1, :]:
        ax.set_xlabel("x (px)")

    arena_center = (960, 560)
    arena_radius = 550

    for i in range(2):
        for ax in axes[:, i]:

            white_circle = plt.Circle(arena_center, arena_radius, color='white', zorder=0.5)
            ax.add_patch(white_circle)

            # Grey fill outside circle — behind everything
            theta = np.linspace(0, 2 * np.pi, 300)
            circle_verts = np.column_stack([arena_center[0] + arena_radius * np.cos(theta),
                                            arena_center[1] + arena_radius * np.sin(theta)])
            xlim, ylim = ax.get_xlim(), ax.get_ylim()

            box_verts = np.array([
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
            outside_patch = PathPatch(Path(verts, codes), color='gray', alpha=0.2, zorder=0, linewidth=0)
            ax.add_patch(outside_patch)

            # Black circle border — above heatmap, below nothing
            border = plt.Circle(arena_center, arena_radius, fill=False, edgecolor='black', linewidth=1.5, zorder=1)
            ax.add_patch(border)


    plt.tight_layout()
    if figure_name:
        plt.savefig(f"{figure_name}", dpi=300)
    plt.show()


def plot_cursor_mde(
    cursor_rmse_grid,
    x_edges,
    y_edges,
    cmap="jet",
    figure_name=None,
    norm=None,
):
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 5))

    extent = [x_edges[0], x_edges[-1], y_edges[-1], y_edges[0]]

    im = ax.imshow(
        cursor_rmse_grid,
        origin="upper",
        aspect="equal",
        extent=extent,
        cmap=cmap,
        norm=norm,
        zorder=1,
    )
    ax.set_title("Cursor MDE (px)")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046)
    cbar.set_label("MDE (px)")
    # if vmin_mde is not None or vmax_mde is not None:
    im.set_clim(vmin=vmin_mde, vmax=vmax_mde)

    arena_center = (960, 560)
    arena_radius = 550

    # White fill inside arena (behind heatmap pixels outside arena)
    white_circle = plt.Circle(arena_center, arena_radius, color='white', zorder=0.5)
    ax.add_patch(white_circle)

    # Grey fill outside arena
    theta = np.linspace(0, 2 * np.pi, 300)
    circle_verts = np.column_stack([
        arena_center[0] + arena_radius * np.cos(theta),
        arena_center[1] + arena_radius * np.sin(theta)
    ])
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    box_verts = np.array([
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
    outside_patch = PathPatch(Path(verts, codes), color='gray', alpha=0.2, zorder=0, linewidth=0)
    ax.add_patch(outside_patch)

    # Arena border
    border = plt.Circle(arena_center, arena_radius, fill=False, edgecolor='black', linewidth=1.5, zorder=2)
    ax.add_patch(border)

    # Magenta exclusion zone circle
    exclusion = plt.Circle(arena_center, 239, fill=False, edgecolor=(1,0,1), linewidth=2.5, linestyle='-', zorder=3)
    ax.add_patch(exclusion)

    plt.tight_layout()
    if figure_name:
        plt.savefig(
            f"{figure_name}",
            dpi=300
        )
    plt.show()


def position_heatmap(x, y, x_edges, y_edges, project_to_circle=True):
    """
    Counts how often (x, y) falls into each grid cell.

    If project_to_circle=True, samples outside the arena are projected radially
    back onto the circle before binning.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    valid_xy = ~np.isnan(x) & ~np.isnan(y)
    x = x[valid_xy]
    y = y[valid_xy]

    if project_to_circle:
        if CENTRE is None or RADIUS is None:
            raise ValueError("CENTRE and RADIUS must be provided when project_to_circle=True.")

        dx = x - CENTRE[0]
        dy = y - CENTRE[1]
        dist = np.sqrt(dx**2 + dy**2)

        outside = dist > RADIUS-cursorRADIUS
        x = x.copy()
        y = y.copy()
        x[outside] = CENTRE[0] + (RADIUS-cursorRADIUS) * dx[outside] / dist[outside]
        y[outside] = CENTRE[1] + (RADIUS-cursorRADIUS) * dy[outside] / dist[outside]

    G = len(x_edges) - 1

    xi = np.digitize(x, x_edges) - 1
    yi = np.digitize(y, y_edges) - 1

    valid = (xi >= 0) & (xi < G) & (yi >= 0) & (yi < G)

    xi = xi[valid]
    yi = yi[valid]

    count_grid = np.zeros((G, G), dtype=int)
    np.add.at(count_grid, (yi, xi), 1)

    return count_grid




# ============================================================
# Main Functions
# ============================================================


def plot_spatial_analysis(control_condition, dataset, number_of_grids=100, figure_name=None):

    cursor_x, cursor_y, target_x, target_y = collect_trajectories_from_dataset(
        dataset,
        trials=control_condition,
        exclude_stuck=True,
    )

    target_rmse_grid, target_cnt, cursor_rmse_grid, cursor_cnt, x_edges, y_edges = rmse_grid_by_target(
        cursor_x=cursor_x,
        cursor_y=cursor_y,
        target_x=target_x,
        target_y=target_y,
        CENTRE=CENTRE,
        RADIUS=RADIUS,
        number_of_grids=number_of_grids
    )

    target_heatmap = position_heatmap(target_x, target_y, x_edges, y_edges)
    cursor_heatmap = position_heatmap(cursor_x, cursor_y, x_edges, y_edges)


    plot_4panel_heatmaps(
        target_rmse_grid=target_rmse_grid,
        target_heatmap=target_heatmap,
        cursor_rmse_grid=cursor_rmse_grid,
        cursor_heatmap=cursor_heatmap,
        x_edges=x_edges,
        y_edges=y_edges,
        figure_name=figure_name
    )




def plot_cursor_MDE_overlay(control_condition, dataset, number_of_grids=100, figure_name=None):

    cursor_x, cursor_y, target_x, target_y = collect_trajectories_from_dataset(
        dataset,
        trials=control_condition,
        exclude_stuck=True,
    )

    target_rmse_grid, target_cnt, cursor_rmse_grid, cursor_cnt, x_edges, y_edges = rmse_grid_by_target(
        cursor_x=cursor_x,
        cursor_y=cursor_y,
        target_x=target_x,
        target_y=target_y,
        CENTRE=CENTRE,
        RADIUS=RADIUS,
        number_of_grids=number_of_grids
    )

    plot_cursor_mde(cursor_rmse_grid=cursor_rmse_grid, x_edges=x_edges, y_edges=y_edges, figure_name=figure_name)
