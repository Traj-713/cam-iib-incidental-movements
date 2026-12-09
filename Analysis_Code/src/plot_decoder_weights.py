import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math




plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 16
plt.rcParams['ytick.labelsize'] = 16
# print(plt.rcParams.keys())
# sys.exit()
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['figure.titlesize'] = 20


def extract_decoder(participant_obj, refit=False):

    if refit:
        pkg = participant_obj['reFit_decoder']
    else:
        pkg = participant_obj['decoder']

    model = pkg['model']
    scaler_x = pkg['scaler_x']
    scaler_y = pkg['scaler_y']
    body_mask = pkg['body_mask']
    feat_mask = pkg['feature_mask']


    try:
        if participant_obj['metadata']['handedness'] == "R":
            dominance = "r"
        elif participant_obj['metadata']['handedness'] == "L":
            dominance = "l"
    except:
        print("MISSING DOMINANCE. ASSUMING RIGHT HANDED")
        dominance="r"

    # print(participant_obj['participant_id'])

    return model, scaler_x, scaler_y, body_mask, feat_mask, dominance





def analyze_model_weights(model, parts_list, suffixes, feat_mask, participant="Test"):
    # 1. Reconstruct all possible feature names
    all_feature_names = []
    for part in parts_list:
        for suffix in suffixes:
            all_feature_names.append(f"{part}_{suffix}")
    
    all_feature_names = np.array(all_feature_names)
    
    # 2. Apply the feat_mask to get names of features actually seen by the model
    # This ensures the dimensions match the model.coef_ shape
    active_feature_names = all_feature_names[feat_mask]
    
    # 3. Extract weights
    # model.coef_ is usually (n_targets, n_features). For cursor X and Y, n_targets = 2.
    weights = model.coef_ 
    
    # Create a DataFrame for easy manipulation
    df_weights = pd.DataFrame(
        weights.T, 
        index=active_feature_names, 
        columns=['Weight_X', 'Weight_Y']
    )
    
    # Add absolute importance for ranking
    df_weights['Abs_Importance'] = df_weights.abs().sum(axis=1)
    df_weights = df_weights.sort_values(by='Abs_Importance', ascending=False)
    
    # 4. Aggregate by Body Part to see which segments matter most
    part_importance = {}
    for part in parts_list:
        # Sum absolute weights for all 7 dimensions of this part
        part_features = [f for f in active_feature_names if f.startswith(part + "_")]
        if part_features:
            part_importance[part] = df_weights.loc[part_features, 'Abs_Importance'].sum()
    
    df_parts = pd.DataFrame.from_dict(part_importance, orient='index', columns=['Total_Weight'])
    df_parts = df_parts.sort_values(by='Total_Weight', ascending=False)

    return df_weights, df_parts




def _draw_skeleton_on_axis(
    ax,
    df_segments,
    title="",
    vmin=0,
    vmax=None,
    cmap_name="RdBu_r",
    show_colorbar=False,
    flip=False          # <-- new parameter
):
    joint_coords = {
        'Pelvis':    (0, 0),
        'Ab':        (0, 1),
        'Chest':     (0, 2),
        'Neck':      (0, 3),
        'Head':      (0, 4),
        'LShoulder': (-1, 2.5),
        'LUArm':     (-2, 2.5),
        'LFArm':     (-3, 2.5),
        'LHand':     (-4, 2.5),
        'RShoulder': (1, 2.5),
        'RUArm':     (2, 2.5),
        'RFArm':     (3, 2.5),
        'RHand':     (4, 2.5),
        'LThigh':    (-1, -1),
        'LShin':     (-1, -3),
        'LFoot':     (-1.5, -3.5),
        'RThigh':    (1, -1),
        'RShin':     (1, -3),
        'RFoot':     (1.5, -3.5)
    }

    if flip:
        joint_coords = {k: (-x, y) for k, (x, y) in joint_coords.items()}

    connections = [
        ('Pelvis', 'Ab'), ('Ab', 'Chest'), ('Chest', 'Neck'), ('Neck', 'Head'),
        ('Chest', 'LShoulder'), ('LShoulder', 'LUArm'), ('LUArm', 'LFArm'), ('LFArm', 'LHand'),
        ('Chest', 'RShoulder'), ('RShoulder', 'RUArm'), ('RUArm', 'RFArm'), ('RFArm', 'RHand'),
        ('Pelvis', 'LThigh'), ('LThigh', 'LShin'), ('LShin', 'LFoot'),
        ('Pelvis', 'RThigh'), ('RThigh', 'RShin'), ('RShin', 'RFoot')
    ]

    cmap = plt.get_cmap(cmap_name)

    if vmax is None:
        vmax = df_segments["Total_Weight"].max() if len(df_segments) > 0 else 1.0

    vmax = max(vmax, 1e-12)

    for parent, child in connections:
        p_coords = joint_coords[parent]
        c_coords = joint_coords[child]

        if child in df_segments.index:
            weight = df_segments.loc[child, "Total_Weight"]
            norm_val = np.clip((weight - vmin) / (vmax - vmin + 1e-12), 0, 1)
            color = cmap(norm_val)
            linewidth = 5 + 10 * norm_val
        else:
            color = 'lightgray'
            linewidth = 2

        # ax.plot(
        #     [p_coords[0], c_coords[0]],
        #     [p_coords[1], c_coords[1]],
        #     color="#515151",
        #     linewidth=40,
        #     solid_capstyle='round',
        #     alpha=1.0,
        #     zorder=0
        # )

        ax.plot(
            [p_coords[0], c_coords[0]],
            [p_coords[1], c_coords[1]],
            color=color,
            linewidth=linewidth,
            solid_capstyle='round',
            zorder=1
        )

        ax.scatter(*c_coords, color='black', s=10, zorder=2)

    ax.scatter(*joint_coords['Pelvis'], color='black', s=10, zorder=2)

    ax.set_title(title)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_colorbar:
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=plt.Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])
        plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)


def plot_skeleton_heatmap_grid(
    master_obj,
    ncols=3,
    figsize_per_plot=(4.5, 3.5),
    cmap_name="RdBu_r",
    shared_colorbar=False,
    refit=False,
    fig_name=None
):
    """
    Plot skeleton heatmaps for all participants in a grid.

    Parameters
    ----------
    master_obj : dict
        Dictionary of participant objects.
    ncols : int
        Number of columns in the subplot grid.
    figsize_per_plot : tuple
        Approximate size per subplot as (width, height).
    cmap_name : str
        Matplotlib colormap name.
    shared_colorbar : bool
        If True, all subplots share the same color scale and one common colorbar.
        If False, each subplot gets its own color scale and its own colorbar.
    """

    participant_results = []

    for participant_id in master_obj:
        model, scaler_x, scaler_y, body_mask, feat_mask, dominance = extract_decoder(master_obj[participant_id], refit=refit)

        if dominance == "r":
            parts_list = [
                'Pelvis',
                'Ab', 'Chest', 'Neck', 'Head',
                'LShoulder', 'LUArm', 'LFArm', 'LHand',
                # 'LThigh', 'LShin', 'LFoot',
                # 'RThigh', 'RShin', 'RFoot'
            ]
        elif dominance == "l":
            parts_list = [
                'Pelvis',
                'Ab', 'Chest', 'Neck', 'Head',
                'RShoulder', 'RUArm', 'RFArm', 'RHand',
            ]
        else:
            print(f"Skipping {participant_id}: unknown dominance '{dominance}'")
            continue

        suffixes = ['qx', 'qy', 'qz', 'qw', 'px', 'py', 'pz']
        df_feat, df_segments = analyze_model_weights(model, parts_list, suffixes, feat_mask)

        if refit == False:
            stuck = master_obj[participant_id].get("proportion_decoder_stuck", np.nan)
            popped = master_obj[participant_id].get("proportion_decoder_popped", np.nan)
        else:
            stuck = master_obj[participant_id].get("proportion_refit_decoder_stuck", np.nan)
            popped = master_obj[participant_id].get("proportion_refit_decoder_popped", np.nan)           

        if dominance =="r":
            title = f"{participant_id}\nstuck: {stuck:.2f}, popped: {popped:.2f}"
        else:
            title = f"{participant_id} (left handed)\nstuck: {stuck:.2f}, popped: {popped:.2f}"

        title = f"{participant_id}"

        participant_results.append({
            "participant_id": participant_id,
            "df_segments": df_segments,
            "title": title,
            "stuck": stuck,
            "flip": dominance == "l" 
        })
        # participant_results.sort(key=lambda x: x["stuck"] if not np.isnan(x["stuck"]) else np.inf)

    if len(participant_results) == 0:
        print("No valid participants found to plot.")
        return

    n_participants = len(participant_results)
    nrows = math.ceil(n_participants / ncols)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows)
    )

    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1 or ncols == 1:
        axes = np.array(axes).reshape(nrows, ncols)

    axes_flat = axes.flatten()

    if shared_colorbar:
        global_max = max(
            result["df_segments"]["Total_Weight"].max()
            for result in participant_results
            if len(result["df_segments"]) > 0
        )
    else:
        global_max = None

    for ax, result in zip(axes_flat, participant_results):
        local_max = (
            result["df_segments"]["Total_Weight"].max()
            if len(result["df_segments"]) > 0 else 1.0
        )
        ax.set_facecolor("gray")
        _draw_skeleton_on_axis(
                    ax=ax,
                    df_segments=result["df_segments"],
                    title=result["title"],
                    vmin=0,
                    vmax=global_max if shared_colorbar else local_max,
                    cmap_name=cmap_name,
                    show_colorbar=not shared_colorbar,
                    flip=result["flip"]     # <-- add this
                )



    for ax in axes_flat[len(participant_results):]:
        ax.axis("off")

    if shared_colorbar:
        sm = plt.cm.ScalarMappable(
            cmap=plt.get_cmap(cmap_name),
            norm=plt.Normalize(vmin=0, vmax=global_max)
        )
        sm.set_array([])

        fig.colorbar(
            sm,
            ax=axes,
            # label="Cumulative Absolute Weight",
            fraction=0.02,
            pad=0.02
        )

    plt.tight_layout()
    if fig_name != None:
        plt.savefig(f"{fig_name}", dpi=300)
    plt.show()
    
def plot_skeleton_grid_from_list(
    master_obj,
    pid_list: list,
    cmap_name: str = "RdBu_r",
    refit: bool = False,
    fig_name: str = None,
):
    """
    Plot skeleton heatmaps for a specified list of participants in rows of 3.

    Parameters
    ----------
    master_obj      : dict   master hierarchy
    pid_list        : list   ordered list of participant IDs to plot
    cmap_name       : str    matplotlib colormap name
    refit           : bool   use refit decoder weights if True
    fig_name        : str    if given, save to the standard figures directory
    """
    filtered_master = {pid: master_obj[pid] for pid in pid_list
                       if pid in master_obj}

    plot_skeleton_heatmap_grid(
        master_obj=filtered_master,
        ncols=3,
        cmap_name=cmap_name,
        # shared_colorbar=shared_colorbar,
        refit=refit,
        fig_name=fig_name,
    )


def plot_decoder_weight_comparison(
    master_obj: dict,
    figsize: tuple = (8, 6),
    fig_name: str = None,
    use_combined: bool = False,
):
    """
    Paired plot comparing total absolute decoder weight magnitude
    between original decoder and refit decoder, one line per participant.

    Lines are coloured green (weight increased) or orange (weight decreased).
    Dots are coloured by a combined performance metric (accumulated error +
    stuck proportion) using a diverging bwr colormap.
    """

    suffixes = ['qx', 'qy', 'qz', 'qw', 'px', 'py', 'pz']
    DECODER_TRIAL_IDS = {6, 8, 10, 12, 14}

    records = []

    for pid, p_dict in master_obj.items():
        row = {"pid": pid}

        # --- decoder weights ---
        for refit, label in [(False, "decoder_total"), (True, "refit_total")]:
            try:
                model, scaler_x, scaler_y, body_mask, feat_mask, dominance = \
                    extract_decoder(p_dict, refit=refit)
            except Exception:
                row[label] = np.nan
                continue

            if dominance == "r":
                parts_list = [
                    'Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
                    'LShoulder', 'LUArm', 'LFArm', 'LHand',
                ]
            elif dominance == "l":
                parts_list = [
                    'Pelvis', 'Ab', 'Chest', 'Neck', 'Head',
                    'RShoulder', 'RUArm', 'RFArm', 'RHand',
                ]
            else:
                row[label] = np.nan
                continue

            _, df_segments = analyze_model_weights(
                model, parts_list, suffixes, feat_mask
            )
            row[label] = df_segments["Total_Weight"].sum()

        # --- accumulated error across non-stuck decoder targets ---
        acc_errors = []
        for trial in p_dict.get("trials", []):
            if trial.get("trial_id") not in DECODER_TRIAL_IDS:
                continue
            for target in trial.get("targets", []):
                if target.get("flags", {}).get("stuck", False):
                    continue
                err = target.get("metrics", {}).get("accumulated_error", np.nan)
                if not np.isnan(err):
                    acc_errors.append(err)

        row["median_acc_error"]   = np.median(acc_errors) if acc_errors else np.nan
        row["proportion_stuck"]   = p_dict.get("proportion_decoder_stuck", np.nan)
        records.append(row)

    # --- filter to participants with all values ---
    valid = [
        r for r in records
        if not np.isnan(r["decoder_total"])
        and not np.isnan(r["refit_total"])
        and not np.isnan(r["median_acc_error"])
        and not np.isnan(r["proportion_stuck"])
    ]

    if not valid:
        print("No participants with complete data found.")
        return

    dec_vals   = np.array([r["decoder_total"]      for r in valid])
    refit_vals = np.array([r["refit_total"]        for r in valid])
    acc_errors = np.array([r["median_acc_error"]   for r in valid])
    stuck      = np.array([r["proportion_stuck"]   for r in valid])

    # --- combined metric ---
    # --- dot metric ---
    if use_combined:
        acc_norm   = (acc_errors - acc_errors.min()) / (acc_errors.ptp() + 1e-12)
        stuck_norm = (stuck      - stuck.min())      / (stuck.ptp()      + 1e-12)
        dot_metric = (acc_norm + stuck_norm) / 2.0
        cbar_label      = "Combined performance metric\n(accumulated error + stuck proportion)"
        cbar_ticks      = [0, 0.5, 1]
        cbar_ticklabels = ["Low (good)", "Medium", "High (bad)"]
        norm = plt.Normalize(vmin=0, vmax=1)
    else:
        dot_metric      = acc_errors
        cbar_label      = "Median accumulated error (px)"
        cbar_ticks      = None
        cbar_ticklabels = None
        norm = plt.Normalize(vmin=acc_errors.min(), vmax=acc_errors.max())

    norm = plt.Normalize(vmin=0, vmax=300)
    cmap        = plt.get_cmap("bwr")
    dot_colours = [cmap(norm(c)) for c in dot_metric]

    # --- plot ---
    fig, ax = plt.subplots(figsize=figsize)

    for dec, ref, dot_col in zip(dec_vals, refit_vals, dot_colours):
        line_colour = "green" if ref > dec else "darkorange"
        ax.plot([0, 1], [dec, ref],
                color=line_colour, alpha=0.5, lw=1.5, zorder=1)
        ax.scatter([0], [dec], color=dot_col, s=80, zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.scatter([1], [ref], color=dot_col, s=80, zorder=3,
                   edgecolors="white", linewidths=0.5)

    # --- group medians ---
    ax.plot([0, 1], [np.median(dec_vals), np.median(refit_vals)],
            color="black", lw=3, zorder=4)
    ax.scatter([0, 1], [np.median(dec_vals), np.median(refit_vals)],
               color="black", s=120, zorder=5)

    # --- legend ---
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="green",      lw=2, label="Weight increased"),
        Line2D([0], [0], color="darkorange", lw=2, label="Weight decreased"),
        Line2D([0], [0], color="black",      lw=3, label="Group median"),
    ]
    ax.legend(handles=legend_elements, fontsize=12)

    # --- colorbar ---

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label(cbar_label, fontsize=11)
    if cbar_ticks is not None:
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels(cbar_ticklabels)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Decoder", "Refit"], fontsize=18)
    ax.set_ylabel("Total absolute weight magnitude")
    ax.set_xlim(-0.3, 1.3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if fig_name is not None:
        plt.savefig(
            f"{fig_name}",
            dpi=300,
        )
    plt.show()

