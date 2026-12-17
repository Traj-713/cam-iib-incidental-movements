import numpy as np
import matplotlib.pyplot as plt
import joblib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.colorbar import ColorbarBase
from scipy import stats
from matplotlib.lines import Line2D
from adjustText import adjust_text
from scipy.stats import wilcoxon
from scipy.stats import mannwhitneyu

import sys

plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
# print(plt.rcParams.keys())
plt.rcParams['legend.fontsize'] = 20

DECODER_TRIAL_IDS = {6, 8, 10, 12, 14}

# results dictionaries
"""

results_correlation_mean = {
    "P01": [0.5626035577165402, 0.6394777131632605, 0.5656307041707613, 0.7100700869350505, 0.6032795577946144],
    "P02": [0.5560311823072659, 0.20727302273578022, 0.5552248096376019, 0.666038725104156],
    "P03": [0.5041863442313721, 0.5754182282972042, 0.4536552625675026, 0.41053608813199166, 0.48460004726299855],
    "P04": [0.27767159656086526, 0.6529702411357288, 0.7600573972118922, 0.6529004748965684, 0.7135364789912173],
    "P05": [0.5145921973643838, 0.7574174530610644, 0.8174046373244575, 0.689560324663549, 0.734105693345885],
    # "P05_2": [0.7843851155856723, 0.6724606859878457, 0.533539373015347, 0.5458762880344527, 0.7852332518703351],
    "P06": [0.7745832281291204, 0.8134486618737258, 0.8883574765412204, 0.806327021368247, 0.8544858012506589],
    "P07": [0.6876695477248369, 0.5430434289595983, 0.7830367225462475, 0.6913318531724546, 0.31583464172282],
    "P08": [0.7643853450447177, 0.9146263089825505, 0.7298737881547843, 0.7156099446867894, 0.7774539668540286],
    "P09": [0.607785027426152, 0.7205017518785721, 0.6057871054748616, 0.8204482787279557, 0.6590625037363708],
    "P10": [0.5525160772509562, 0.6946273140988579, 0.5681242438337529, 0.7440188031519468, 0.5879325549782634],
    "P11": [0.1353376183439199, 0.4686105959430688, 0.42225203280664414, 0.6285241755493427, 0.11723580515385462],        # outlier
    "P12": [0.6462957090388914, 0.7108355318901414, 0.30692258049805277, 0.5456445059816438],
    "P13": [0.5896321576855328, 0.37698755820166086, 0.4482655893396031, 0.6650794965845187, 0.441049348953157],           # outlier
    # "P13_2": [0.5581252117915125, 0.5390588689608246, 0.23718142362644312, 0.46875674914934284, 0.5701458144253466],
    "P14": [0.5966297065176569, 0.6965543958835116, 0.7885715446987611, 0.8186435349724268, 0.845683216986653],
    "P15": [0.8507741397559795, 0.5774361140587847, 0.2927388676279829, 0.680516152178186, 0.7883675820840566],
}



results_correlation_mean_followUp = {
    "P13": [0.5896321576855328, 0.37698755820166086, 0.4482655893396031, 0.6650794965845187, 0.441049348953157],           # outlier
    "P13_2": [0.5581252117915125, 0.5390588689608246, 0.23718142362644312, 0.46875674914934284, 0.5701458144253466],
    "P05": [0.5145921973643838, 0.7574174530610644, 0.8174046373244575, 0.689560324663549, 0.734105693345885],
    "P05_2": [0.7843851155856723, 0.6724606859878457, 0.533539373015347, 0.5458762880344527, 0.7852332518703351],
}


results_correlation_mean_reFIT = {
    "P01": [0.8229762462392448, 0.5899980779132238, 0.5349927490071912, 0.6957044398810718, 0.6296149896734049, 0.6747939218853702, 0.4616138848504836, 0.23383750100525214, 0.5799260302571838, 0.39920739473393274],
    "P02": [0.678304575456498, 0.46610313401407844, 0.3941698468055939, 0.8133903713383094, 0.6110846451954138, 0.3617618481693651, 0.2754559831939282, -0.0006743277663457392, 0.12942972873038383, 0.49170748788433083],
    "P03": [0.4632296720655149, 0.2532052240551066, 0.3321561576740698, 0.5002394233055294, 0.6676044449930073, 0.5602210330208498, 0.4078387592335271, 0.12968156573921974, 0.02461222404437266, 0.45045153791448744],
    "P04": [0.6504774329926497, 0.5792728554425696, 0.7658048508969233, 0.7755211526911898, 0.7392924168076365, 0.8893289748126108, 0.8001256961436423, 0.4378093443104138, 0.7402480644548738, 0.7873729112413415],
    "P05": [0.48099309673648816, 0.6998358850852195, 0.7639490071704116, 0.6111740194473818, 0.5813346829221928, 0.5070528118077597, 0.37271687478505844, 0.6553518464427244, 0.20585830806773334, 0.3043099058030997],
    # "P05_2": [0.6957866593631805, 0.7560491884532367, 0.3870600761553453, 0.7590165844328955, 0.7398976485040243, 0.6403360323087108, 0.43927320937601305, 0.3344772648181449, 0.7454801650928532, 0.4639851813966519],
    "P06": [0.8220826153833249, 0.7789634305897855, 0.7984441056206435, 0.8473730487359601, 0.7698649870387297, 0.5691260835099434, 0.5142020981502043, 0.699737097968683, 0.6305762605103945, 0.27300662624220623],
    "P07": [0.7294683505348774, 0.7924719228564523, 0.8311432296244119, 0.7119171830020039, 0.7439848383033608, 0.5268435194576448, 0.763721297194017, 0.5377083764186781, 0.8550700434338201, 0.7438004591985632],
    "P08": [0.7733850348357999, 0.9041061989391534, 0.7280807273677683, 0.804090103226033, 0.8585632904855038, 0.7545021360820348, 0.7446719454923914, 0.6922763315490368, 0.3923167429261535, 0.6249714510860604],
    "P09": [0.6556023010551211, 0.7352844307472021, 0.6166637282320215, 0.8202286788036672, 0.7384646643660997, 0.7438540657917418, 0.6369614187519562, 0.7237793359548402, 0.5704512902445527, 0.5594130993612868],
    "P10": [0.517013935721593, 0.6166356130206312, 0.25948026719929634, 0.6804854719825575, 0.5818994445403789, 0.210632488172087, 0.6412988742186467, 0.01881863908112237, 0.4916651849008186, 0.38194171761898515],
    "P11": [0.757831977679772, 0.6622876446850339, 0.6269935885229649, 0.6405378646335028, 0.3363431399482837, 0.3133645316211248, 0.6093353885597921, 0.5432748802005809, 0.44753015296662224, 0.47060296976099364],
    "P12": [-0.035954167335320246, 0.698471352324805, 0.6800647628198084, 0.3597931317559704, 0.6716457210564547, 0.10779069329228055, 0.5134416541185365, 0.5286010879662486, 0.6111336567937438, 0.5987502597754513],
    "P13": [0.6650214516506086, 0.8435217501415405, 0.46913410525516075, 0.5969966539377926, 0.38430046094792053, 0.5560527763398017, 0.05380359397187729, 0.5431936162644208, 0.38681684050805987, 0.09981303751660561],
    # "P13_2": [0.6316610966367452, 0.7408122077487833, 0.5163212006328486, 0.5509083544910596, 0.7065354863497277, 0.35360519567325327, 0.28028418775516933, 0.06858070267264671, 0.0004687919259588613, 0.4390568646832168],
    "P14": [0.7255948815675766, 0.7119613034265889, 0.7664851580543317, 0.7134670960687572, 0.6775022252453378, 0.7396795692306792, 0.4597119626197469, 0.38504856349424865, 0.7166373447931231, 0.503046552308131],
    "P15": [0.8247157389767122, 0.6669053070750075, 0.24031681144243527, 0.7674308870368927, 0.790889049492984, 0.35053251814685127, 0.8641081729504396, 0.7344244405401799, 0.6336262393359202, 0.6152651036612832],
}

"""

def build_prop_dict(master_obj):
    prop_dict = {}

    hierarchies = master_obj.values() if isinstance(master_obj, dict) else master_obj

    for h in hierarchies:
        pid = h.get("participant_id", None)
        if pid is None:
            continue

        popped = 0
        stuck = 0

        for trial in h.get("trials", []):
            if trial.get("control_label") == "decoder":
                popped += trial.get("n_targets_popped", 0)
                stuck += trial.get("n_targets_stuck", 0)

        total = 50 #popped + stuck
        if total > 0:
            prop_dict[pid] = (popped / total, stuck / total)
        else:
            prop_dict[pid] = (np.nan, np.nan)

    return prop_dict

def plot_metric_bar_chart_xy(results_x, results_y, results_mean, master_obj, ylabel, save_path):
    prop_dict = build_prop_dict(master_obj)

    participants = list(results_mean.keys())
    participants = sorted(
        participants,
        key=lambda p: prop_dict.get(p, (np.nan, np.nan))[0],
        reverse=True
    )

    means_x    = [np.mean(results_x[p])    for p in participants]
    means_y    = [np.mean(results_y[p])    for p in participants]
    # means_mean = [np.mean(results_mean[p]) for p in participants]

    stds_x    = [np.std(results_x[p])    for p in participants]
    stds_y    = [np.std(results_y[p])    for p in participants]
    # stds_mean = [np.std(results_mean[p]) for p in participants]

    x = np.arange(len(participants))
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 6))

    bars_x    = ax.bar(x - width, means_x,    width, yerr=stds_x,    capsize=4, label='X',    alpha=0.8)
    bars_y    = ax.bar(x,         means_y,    width, yerr=stds_y,    capsize=4, label='Y',    alpha=0.8)
    # bars_mean = ax.bar(x + width, means_mean, width, yerr=stds_mean, capsize=4, label='Mean', alpha=0.8)

    for i, p in enumerate(participants):
        jitter = np.linspace(-0.04, 0.04, len(results_x[p]))
        ax.scatter(np.full(len(results_x[p]),    x[i] - width) + jitter, results_x[p],    color='black', s=20, alpha=0.65, zorder=3)
        ax.scatter(np.full(len(results_y[p]),    x[i])         + jitter, results_y[p],    color='black', s=20, alpha=0.65, zorder=3)
        # ax.scatter(np.full(len(results_mean[p]), x[i] + width) + jitter, results_mean[p], color='black', s=20, alpha=0.65, zorder=3)

    labels = []
    for p in participants:
        p_prop, s_prop = prop_dict.get(p, (np.nan, np.nan))
        labels.append(f"{p}\nP:{p_prop:.2f}\nS:{s_prop:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=14)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


def plot_bar_chart(results, participants, ylabel, save_path=None):
    prop_dict = build_prop_dict(participants)

    # keep only participants that are in results
    participants = list(results.keys())

    # sort by proportion popped (highest first)
    # participants = sorted(
    #     participants,
    #     key=lambda p: prop_dict.get(p, (np.nan, np.nan))[0],
    #     reverse=True
    # )

    means = [np.mean(results[p]) for p in participants]
    stds = [np.std(results[p]) for p in participants]
    x = np.arange(len(participants))

    plt.figure(figsize=(12, 5))
    plt.bar(x, means, yerr=stds, capsize=6)

    for i, p in enumerate(participants):
        vals = np.array(results[p])
        jitter = np.linspace(-0.08, 0.08, len(vals))
        plt.scatter(np.full(len(vals), x[i]) + jitter, vals, color='black', s=25, alpha=0.65)

    plt.xticks(x, [p for p in participants], fontsize=20)

    # for i, p in enumerate(participants):
    #     p_prop, s_prop = prop_dict.get(p, (np.nan, np.nan))
    #     plt.annotate(
    #         f"P:{p_prop:.2f}\nS:{s_prop:.2f}",
    #         xy=(x[i], 0), xycoords=("data", "axes fraction"),
    #         xytext=(0, -32), textcoords="offset points",
    #         ha="center", va="top", fontsize=14
    #     )

    plt.subplots_adjust(bottom=0.15)

    plt.ylabel(ylabel)
    plt.xlabel("Participants")
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()



def plot_followup_bar(
    results_followup: dict,
    ylabel='Correlation',
    save_path=None,
):
    """
    Bar chart comparing original vs follow-up session scores for participants
    who completed a second session. Each participant gets two side-by-side bars
    (original and follow-up), with individual target scores overlaid as scatter.

    Parameters
    ----------
    results_followup : dict  {pid: [r_per_target, ...]}, containing both
                             original ('PXX') and follow-up ('PXX_2') keys
    ylabel           : str   y-axis label
    save_path        : str   output path
    """
    ORIGINAL_COLOUR = "steelblue"
    FOLLOWUP_COLOUR = "darkorange"

    # ── Pair up original / follow-up ──────────────────────────────────────
    followup_keys = [p for p in results_followup if p.endswith("_2")]
    pairs = [(fu.replace("_2", ""), fu) for fu in sorted(followup_keys)
             if fu.replace("_2", "") in results_followup]

    if not pairs:
        raise ValueError("No paired original/follow-up entries found.")

    # ── Build bar positions ───────────────────────────────────────────────
    bar_width   = 0.35
    group_gap   = 1.0          # x distance between participant groups
    x_positions = np.arange(len(pairs)) * group_gap

    fig, ax = plt.subplots(figsize=(3+2 * len(pairs), 4.5))

    rng = np.random.default_rng(seed=42)

    for i, (base_key, fu_key) in enumerate(pairs):
        x_orig = x_positions[i] - bar_width / 2
        x_fu   = x_positions[i] + bar_width / 2

        orig_vals = np.array(results_followup[base_key])
        fu_vals   = np.array(results_followup[fu_key])

        orig_mean, orig_std = np.mean(orig_vals), np.std(orig_vals)
        fu_mean,   fu_std   = np.mean(fu_vals),   np.std(fu_vals)

        # Bars
        ax.bar(x_orig, orig_mean, width=bar_width, color=ORIGINAL_COLOUR,
               alpha=0.85, zorder=2, label="Original" if i == 0 else "_nolegend_")
        ax.bar(x_fu,   fu_mean,   width=bar_width, color=FOLLOWUP_COLOUR,
               alpha=0.85, zorder=2, label="Follow-up" if i == 0 else "_nolegend_")

        # Error bars
        ax.errorbar(x_orig, orig_mean, yerr=orig_std,
                    fmt="none", ecolor="black", elinewidth=1.5, capsize=5, zorder=3)
        ax.errorbar(x_fu,   fu_mean,   yerr=fu_std,
                    fmt="none", ecolor="black", elinewidth=1.5, capsize=5, zorder=3)

        # Individual scatter points
        jitter_orig = rng.uniform(-0.06, 0.06, size=len(orig_vals))
        jitter_fu   = rng.uniform(-0.06, 0.06, size=len(fu_vals))
        ax.scatter(x_orig + jitter_orig, orig_vals,
                   color="black", s=25, alpha=0.65, zorder=4)
        ax.scatter(x_fu   + jitter_fu,   fu_vals,
                   color="black", s=25, alpha=0.65, zorder=4)

    # ── Axes formatting ───────────────────────────────────────────────────
    ax.set_xticks(x_positions)
    ax.set_xticklabels([base for base, _ in pairs])
    ax.set_ylabel(ylabel)
    ax.set_ylim((0,1))
    # ax.axhline(0, linestyle="--", linewidth=1, color="black", alpha=0.4)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()

def plot_followup_strip(
    results_followup: dict,
    ylabel: str,
    save_path: str,
    show_labels: bool = False,
):
    ORIGINAL_COLOUR = "steelblue"
    FOLLOWUP_COLOUR = "darkorange"

    # ── Pair up original / follow-up ──────────────────────────────────────
    followup_keys = [p for p in results_followup if p.endswith("_2")]
    pairs = [(fu.replace("_2", ""), fu) for fu in sorted(followup_keys)
             if fu.replace("_2", "") in results_followup]

    if not pairs:
        raise ValueError("No paired original/follow-up entries found.")

    # ── Compute per-participant means ─────────────────────────────────────
    orig_means = {}
    fu_means   = {}
    for base_key, fu_key in pairs:
        orig_means[base_key] = np.nanmean(results_followup[base_key])
        fu_means[base_key]   = np.nanmean(results_followup[fu_key])

    pids = [base for base, _ in pairs]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_facecolor("#d5d5d5")

    x_orig, x_fu = 1, 2
    rng    = np.random.default_rng(seed=42)
    jitter = rng.uniform(-0.06, 0.06, size=len(pids))

    # ── Connecting lines ──────────────────────────────────────────────────
    for i, pid in enumerate(pids):
        ax.plot(
            [x_orig + jitter[i], x_fu + jitter[i]],
            [orig_means[pid], fu_means[pid]],
            color="grey", lw=0.8, alpha=0.5, zorder=2,
        )

    # ── Scatter points ────────────────────────────────────────────────────
    for i, pid in enumerate(pids):
        ax.scatter(x_orig + jitter[i], orig_means[pid],
                   color=ORIGINAL_COLOUR, s=80, zorder=3, alpha=0.85)
        ax.scatter(x_fu   + jitter[i], fu_means[pid],
                   color=FOLLOWUP_COLOUR, s=80, zorder=3, alpha=0.85)
        if show_labels:
            ax.annotate(pid,
                        xy=(x_fu + jitter[i], fu_means[pid]),
                        xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=14)

    # ── Mean ± std bars ───────────────────────────────────────────────────
    orig_vals = np.array([orig_means[p] for p in pids])
    fu_vals   = np.array([fu_means[p]   for p in pids])

    for x_centre, vals, colour in [
        (x_orig, orig_vals, ORIGINAL_COLOUR),
        (x_fu,   fu_vals,   FOLLOWUP_COLOUR),
    ]:
        mean = np.mean(vals)
        std  = np.std(vals)
        ax.plot([x_centre - 0.18, x_centre + 0.18], [mean, mean],
                color=colour, linewidth=2.5, zorder=4)
        ax.errorbar(x_centre, mean, yerr=std,
                    fmt="none", ecolor=colour, elinewidth=2,
                    capsize=6, zorder=4)
        x_offset = 0.22 if x_centre == x_orig else -0.22
        ha       = "left" if x_centre == x_orig else "right"
        ax.annotate(
            f"$\\bar{{r}}$ = {mean:.3f}",
            xy=(x_centre + x_offset, mean),
            ha=ha, va="center", fontsize=20, color=colour,
        )

    # ── Significance test ─────────────────────────────────────────────────
    from scipy.stats import wilcoxon
    if len(orig_vals) >= 4:
        stat, p_val = wilcoxon(orig_vals, fu_vals, zero_method='wilcox')
        print(f"Wilcoxon signed-rank test (Original vs Follow-up): stat={stat:.3f}, p={p_val:.3f}")
        print(f"n={len(pids)}")
    else:
        print(f"Too few pairs for Wilcoxon test (n={len(pids)})")

    # ── Axes formatting ───────────────────────────────────────────────────
    ax.set_xticks([x_orig, x_fu])
    ax.set_xticklabels(["Original", "Follow-up"], fontsize=20)
    ax.set_xlim(0.6, 2.4)
    ax.set_ylim(0.2, 0.9)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.grid(axis="y", alpha=1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()





def build_error_dict(master_obj, error, skip_stuck=False):
    """
    Returns a dict keyed by participant_id mapping to mean steady_state_error
    across all decoder trials, excluding stuck targets (flags['stuck'] == True).
    Divides by (1 - overall_stuck_proportion) to correct for stuck targets.
    NaN if no valid targets found.
    """
    prop_dict = build_prop_dict(master_obj)
    result = {}
    for pid, participant in master_obj.items():
        sse_values = []
        for trial in participant["trials"]:
            if trial["trial_id"] not in DECODER_TRIAL_IDS:
                continue
            for target in trial["targets"]:
                if target["flags"]["stuck"] and skip_stuck:
                    continue
                sse = target["metrics"][error]
                if not np.isnan(sse):
                    sse_values.append(sse)
        
        if sse_values:
            median_sse = np.median(sse_values)
            _, stuck_prop = prop_dict.get(pid, (np.nan, np.nan))
            if not np.isnan(stuck_prop) and stuck_prop < 1:
                result[pid] = median_sse #/ (1 - stuck_prop)
            else:
                result[pid] = np.nan
        else:
            result[pid] = np.nan
    return result


def plot_metric_scatter_sse(results, participant_set, ylabel, save_path=None,
                            show_labels=False, show_regression=True,
                            show_suspicious_colour=False, error="accumulated_error",
                            outliers=None, skip_stuck=False):

    master_obj=participant_set
    sse_dict  = build_error_dict(master_obj, error=error, skip_stuck=skip_stuck)
    prop_dict = build_prop_dict(master_obj)
    participants = list(results.keys())
    means = {p: np.mean(results[p]) for p in participants}
    stds  = {p: np.std(results[p])  for p in participants}

    outliers = outliers or []

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_facecolor("#d5d5d5")

    cmap        = plt.cm.RdYlGn_r          # green (0) → red (1)
    norm        = mcolors.Normalize(vmin=0, vmax=1)
    scalar_map  = plt.cm.ScalarMappable(norm=norm, cmap="Reds")

    texts        = []
    point_artists = []

    for p in participants:
        sse = sse_dict.get(p, np.nan)
        if np.isnan(sse) or np.isnan(means[p]):
            continue

        is_outlier = p in outliers
        _, stuck_prop = prop_dict.get(p, (np.nan, np.nan))
        stuck_prop = 0.0 if np.isnan(stuck_prop) else stuck_prop

        if show_suspicious_colour:
            suspicious = master_obj[p]["metadata"]["suspicious"]
            colour = "darkviolet" if suspicious else "green"
        else:
            colour = scalar_map.to_rgba(stuck_prop)

        eb = ax.errorbar(
            sse, means[p],
            yerr=stds[p],
            fmt='D' if is_outlier else 'o',
            color=colour if not is_outlier else "deeppink",
            ecolor='black', elinewidth=1, capsize=4,
            markersize=8,
            markeredgewidth=1,
            zorder=3
        )

        point_artists.append(eb[0])

        if show_labels:
            texts.append(ax.text(
                sse, means[p], str(p),
                #ha='left', va='center', 
                fontsize=14
            ))

    if show_labels:
        adjust_text(
            texts,
            add_objects=point_artists,
            ax=ax,
            expand=(1.5, 1.5),          #1.3
            force_text=(0.5, 0.5),      # 0.5
            force_objects=(0.8, 0.8),
        )
        # ax.annotate(
        #     str(p),
        #     xy=(sse, means[p]),
        #     xytext=(10, 0),
        #     textcoords='offset points',
        #     ha='left', va='center',
        #     fontsize=14
        # )

    # ── Colorbar ──────────────────────────────────────────────────────────
    if not show_suspicious_colour:
        cbar = plt.colorbar(scalar_map, ax=ax, pad=0.02)
        cbar.set_label('Stuck proportion', fontsize=20)
        cbar.ax.tick_params(labelsize=20)

    # ── Legend ────────────────────────────────────────────────────────────
    legend_elements = []
    if show_suspicious_colour:
        legend_elements += [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
                   markersize=9, label='Naive'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='darkviolet',
                   markersize=9, label='Suspicious'),
        ]
    if outliers:
        legend_elements.append(
            Line2D([0], [0], marker='D', color='k', markerfacecolor='deeppink',
                   markersize=10, label='Outlier')
        )
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right')

    if show_regression:
        valid = [p for p in participants
                 if not np.isnan(sse_dict.get(p, np.nan))
                 and not np.isnan(means[p])]

        if show_suspicious_colour:
            groups = {
                'Naive':      {'colour': 'green',      'participants': []},
                'Suspicious': {'colour': 'darkviolet',  'participants': []},
            }
            for p in valid:
                key = 'Suspicious' if master_obj[p]["metadata"]["suspicious"] else 'Naive'
                groups[key]['participants'].append(p)

            for label, grp in groups.items():
                pts = grp['participants']
                if len(pts) < 3:
                    continue
                x_vals = np.array([sse_dict[p] for p in pts])
                y_vals = np.array([means[p]    for p in pts])
                slope, intercept, r, p_val, _ = stats.linregress(x_vals, y_vals)
                x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
                ax.plot(x_line, slope * x_line + intercept,
                        color=grp['colour'], linewidth=1.5, linestyle='--', zorder=2)
                ax.annotate(
                    f"{label}: $R^2$={r**2:.3f}, $p$={p_val:.3f}",
                    xy=(0.05, 0.25 if label == 'Naive' else 0.15),
                    xycoords='axes fraction',
                    ha='left', va='top', fontsize=16,
                    color=grp['colour'],
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor=grp['colour'], alpha=0.8)
                )
        else:
            x_all  = np.array([sse_dict[p] for p in valid])
            y_all  = np.array([means[p]    for p in valid])

            valid_no_out = [p for p in valid if p not in outliers]
            x_filt = np.array([sse_dict[p] for p in valid_no_out])
            y_filt = np.array([means[p]    for p in valid_no_out])

            annotation_y = 0.30

            if len(valid) >= 3:
                slope, intercept, r, p_val, _ = stats.linregress(x_all, y_all)
                x_line = np.linspace(x_all.min(), x_all.max(), 100)
                ax.plot(x_line, slope * x_line + intercept,
                        color='blue', linewidth=2, linestyle='--',
                        zorder=2, label='OLS fit (all)', alpha=0.8)
                ax.annotate(
                    f"$R^2$ = {r**2:.3f}\n$p$ = {p_val:.3f}",
                    xy=(0.05, annotation_y), xycoords='axes fraction',
                    ha='left', va='top', fontsize=16,
                    color='black',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor='black', alpha=0.8)
                )
                annotation_y -= 0.10

            if outliers and len(valid_no_out) >= 3:
                slope, intercept, r, p_val, _ = stats.linregress(x_filt, y_filt)
                x_line = np.linspace(x_filt.min(), x_filt.max(), 100)
                ax.plot(x_line, slope * x_line + intercept,
                        color='blue', linewidth=2, linestyle='--',
                        zorder=2, label='OLS fit (outliers excluded)')
                ax.annotate(
                    f"Outliers excluded: $R^2$ = {r**2:.3f}, $p$ = {p_val:.3f}",
                    xy=(0.05, annotation_y), xycoords='axes fraction',
                    ha='left', va='top', fontsize=14,
                    color='blue',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor='blue', alpha=0.8)
                )

    ax.set_xlabel('Median accumulated error')# / (1 - stuck proportion) (px)')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=1)
    # ax.set_xscale('log')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()



def plot_suspicious_strip(results, master_obj, ylabel='Correlation', save_path=None,
                          show_labels=False):
    naive_pts      = {}
    suspicious_pts = {}

    for p in results:
        if p not in master_obj:
            continue
        mean_r = np.nanmean(results[p])
        if np.isnan(mean_r):
            continue
        if master_obj[p]["metadata"]["suspicious"]:
            suspicious_pts[p] = mean_r
        else:
            naive_pts[p] = mean_r

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_facecolor("#d5d5d5")

    group_data    = [list(naive_pts.values()), list(suspicious_pts.values())]
    group_labels  = ["Naive", "Suspicious"]
    group_colours = ["green", "darkviolet"]
    x_positions   = [1, 2]

    rng = np.random.default_rng(seed=42)
    count = 0
    for x_centre, data, colour, label in zip(x_positions, group_data,
                                              group_colours, group_labels):
        if not data:
            continue

        jitter = rng.uniform(-0.08, 0.08, size=len(data))
        for i, (pid, val) in enumerate(zip(
            naive_pts if label == "Naive" else suspicious_pts, data
        )):
            ax.scatter(x_centre + jitter[i], val,
                       color=colour, s=80, zorder=3, alpha=0.85)
            if show_labels:
                ax.annotate(
                    str(pid),
                    xy=(x_centre + jitter[i], val),
                    xytext=(6, 0), textcoords='offset points',
                    ha='left', va='center', fontsize=16
                )

        group_mean = np.mean(data)
        group_std  = np.std(data)
        ax.plot([x_centre - 0.18, x_centre + 0.18], [group_mean, group_mean],
                color=colour, linewidth=2.5, zorder=4)
        ax.errorbar(x_centre, group_mean, yerr=group_std,
                    fmt='none', ecolor=colour, elinewidth=2,
                    capsize=6, zorder=4)
        x_offset = 0.21 if x_centre == 1 else -0.21
        ha       = "left" if x_centre == 1 else "right"
        ax.annotate(
            f"$\\bar{{r}}$ = {group_mean:.3f}",
            xy=(x_centre + x_offset, group_mean),
            ha=ha, va='center', fontsize=20,
            color=colour
        )
        ax.plot([x_centre - 0.18, x_centre + 0.18], [group_mean, group_mean],
                color=colour, linewidth=2.5, zorder=4)
        ax.errorbar(x_centre, group_mean, yerr=group_std,
                    fmt='none', ecolor=colour, elinewidth=2,
                    capsize=6, zorder=4)


    ax.set_xticks(x_positions)
    ax.set_xticklabels(group_labels, fontsize=20)
    ax.set_xlim(0.75, 2.25)
    ax.set_ylim(0.2, 0.9)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.axhline(0, linestyle='--', linewidth=1, color='black', alpha=0.4)
    ax.grid(axis='y', alpha=1)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
               markersize=11, label='Naive'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='darkviolet',
               markersize=11, label='Suspicious'),
    ]
    # ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()


    naive_vals = np.array(list(naive_pts.values()))
    sus_vals   = np.array(list(suspicious_pts.values()))

    stat, p = mannwhitneyu(naive_vals, sus_vals, alternative='two-sided')
    print(f"Mann-Whitney U test (Naive vs Suspicious): stat={stat:.3f}, p={p:.3f}")
    print(f"Naive:      n={len(naive_vals)}, mean r={np.mean(naive_vals):.3f}")
    print(f"Suspicious: n={len(sus_vals)}, mean r={np.mean(sus_vals):.3f}")
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_decoder_refit_strip(
    results_decoder: dict,
    results_refit: dict,
    ylabel="Correlation",
    save_path=None,
    show_labels: bool = False,
):
    """
    Strip plot comparing mean per-participant Pearson r for Decoder vs Refit
    conditions. Points are connected per participant. Mean ± std bars shown.

    Parameters
    ----------
    results_decoder : dict  {pid: [r_per_target, ...]}
    results_refit   : dict  {pid: [r_per_target, ...]}
    ylabel          : str   y-axis label
    save_path       : str   output path
    show_labels     : bool  annotate participant IDs
    """
    DECODER_COLOUR = "darkorange"
    REFIT_COLOUR   = "#9B111E"   # ruby red

    # ── Compute per-participant means ─────────────────────────────────────
    pids = sorted(set(results_decoder) & set(results_refit))

    decoder_means = {}
    refit_means   = {}
    for pid in pids:
        d = np.nanmean(results_decoder[pid])
        r = np.nanmean(results_refit[pid][:5])
        if np.isnan(d) or np.isnan(r):
            continue
        decoder_means[pid] = d
        refit_means[pid]   = r

    pids = sorted(decoder_means)   # only participants with both values

    decoder_vals = np.array([decoder_means[p] for p in pids])
    refit_vals   = np.array([refit_means[p]   for p in pids])

    # ── Layout ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_facecolor("#d5d5d5")

    x_decoder, x_refit = 1, 2
    rng = np.random.default_rng(seed=42)
    jitter = rng.uniform(-0.06, 0.06, size=len(pids))

    # # ── Connecting lines ──────────────────────────────────────────────────
    # for i in range(len(pids)):
    #     ax.plot(
    #         [x_decoder + jitter[i], x_refit + jitter[i]],
    #         [decoder_vals[i], refit_vals[i]],
    #         color="grey", lw=0.8, alpha=0.5, zorder=2,
    #     )

    # ── Scatter points ────────────────────────────────────────────────────
    for i, pid in enumerate(pids):
        ax.scatter(x_decoder + jitter[i], decoder_vals[i],
                   color=DECODER_COLOUR, s=80, zorder=3, alpha=0.85)
        ax.scatter(x_refit   + jitter[i], refit_vals[i],
                   color=REFIT_COLOUR,   s=80, zorder=3, alpha=0.85)
        if show_labels:
            ax.annotate(pid,
                        xy=(x_refit + jitter[i], refit_vals[i]),
                        xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=9)

    # ── Mean ± std bars ───────────────────────────────────────────────────
    dummy=-0.02
    for x_centre, vals, colour in [
        (x_decoder, decoder_vals, DECODER_COLOUR),
        (x_refit,   refit_vals,   REFIT_COLOUR),
    ]:
        mean = np.mean(vals)
        std  = np.std(vals)
        ax.plot([x_centre - 0.18, x_centre + 0.18], [mean, mean],
                color=colour, linewidth=2.5, zorder=4)
        ax.errorbar(x_centre, mean, yerr=std,
                    fmt="none", ecolor=colour, elinewidth=2,
                    capsize=6, zorder=4)
        x_offset = 0.22 if x_centre == x_decoder else -0.22
        ha       = "right" if not x_centre == x_decoder else "left"
        ax.annotate(
            f"$\\bar{{r}}$ = {mean:.3f}",
            xy=(x_centre + x_offset, mean+dummy),
            ha=ha, va="center", fontsize=20, color=colour,
        )
        dummy+=0.04

    # ── Axes formatting ───────────────────────────────────────────────────
    ax.set_xticks([x_decoder, x_refit])
    ax.set_xticklabels(["Decoder", "ReFIT"], fontsize=20)
    ax.set_xlim(0.6, 2.4)
    ax.set_ylim(0.2, 0.9)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.axhline(0, linestyle="--", linewidth=1, color="black", alpha=0.4)
    ax.grid(axis="y", alpha=1)

    # legend_elements = [
    #     Line2D([0], [0], marker="o", color="w",
    #            markerfacecolor=DECODER_COLOUR, markersize=10, label="Decoder"),
    #     Line2D([0], [0], marker="o", color="w",
    #            markerfacecolor=REFIT_COLOUR,   markersize=10, label="Refit"),
    # ]
    # ax.legend(handles=legend_elements, loc="lower right", fontsize=16)

    stat, p_val = wilcoxon(decoder_vals, refit_vals, zero_method='wilcox')
    print(f"Wilcoxon signed-rank test (Decoder vs Refit): stat={stat:.3f}, p={p_val:.3f}")
    print(f"n={len(pids)}")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def build_refit_error_dict(master_obj, error="accumulated_error"):
    """
    Returns a dict keyed by participant_id mapping to median error
    across refit trial (trial 16), excluding stuck targets.
    Divided by (1 - stuck_proportion) to penalise stuck targets.
    NaN if no valid targets found.
    """
    result = {}
    for pid, participant in master_obj.items():
        sse_values = []
        n_stuck = 0
        n_total = 0
        for trial in participant["trials"]:
            if trial["trial_id"] != 16:
                continue
            for target in trial["targets"]:
                n_total += 1
                if target["flags"]["stuck"]:
                    n_stuck += 1
                    continue
                val = target["metrics"][error]
                if not np.isnan(val):
                    sse_values.append(val)

        if sse_values and n_total > 0:
            stuck_prop = n_stuck / n_total
            median_val = np.median(sse_values)
            result[pid] = median_val / (1 - stuck_prop) if stuck_prop < 1 else np.nan
        else:
            result[pid] = np.nan
    return result



def plot_1x2_decoder_refit_grid(
    master_obj,
    connect_participants: bool = True,
    connect_medians: bool = True,
    error: str = "accumulated_error",
    save_path: str = None,
):
    """
    1×2 strip plots comparing Decoder vs Refit across all participants.

    Left  : y-axis = accumulated error (via build_error_dict / build_refit_error_dict)
    Right : y-axis = stuck proportion

    Parameters
    ----------
    master_obj           : dict   master hierarchy
    connect_participants : bool   draw per-participant decoder→refit lines
    connect_medians      : bool   draw a line connecting the two median markers
    error                : str    error metric key passed to build_error_dict
    save_path            : str    optional output path
    """
    DECODER_COLOUR = "darkorange"
    REFIT_COLOUR   = "#9B111E"
    IMPROVE_COLOUR = "#2ca02c"
    WORSEN_COLOUR  =  "#d62728"
    MEDIAN_COLOUR  = "black"

    # ── Build data dicts ──────────────────────────────────────────────────
    decoder_error = build_error_dict(master_obj, error=error)
    refit_error   = build_refit_error_dict(master_obj, error=error)
    prop_dict     = build_prop_dict(master_obj)

    all_pids = sorted(
        p for p in master_obj
        if not np.isnan(decoder_error.get(p, np.nan))
        and not np.isnan(refit_error.get(p, np.nan))
        and not np.isnan(prop_dict.get(p, (np.nan, np.nan))[1])
    )

    def get_refit_stuck_vals(pids):
        vals = []
        for p in pids:
            n_stuck = 0
            n_total = 0
            for trial in master_obj[p]["trials"]:
                if trial["trial_id"] != 16:
                    continue
                for target in trial["targets"]:
                    n_total += 1
                    if target["flags"]["stuck"]:
                        n_stuck += 1
            vals.append(n_stuck / n_total if n_total > 0 else np.nan)
        return np.array(vals)

    col_specs = [
        (
            np.array([decoder_error[p] for p in all_pids]),
            np.array([refit_error[p]   for p in all_pids]),
            "Accumulated error (px)",
            True,
        ),
        (
            np.array([prop_dict[p][1]  for p in all_pids]),
            get_refit_stuck_vals(all_pids),
            "Stuck proportion",
            False,
        ),
    ]

    # ── Figure layout ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.subplots_adjust(wspace=0.3)

    rng = np.random.default_rng(seed=42)
    x_decoder, x_refit = 1, 2

    for ax, (dec_vals, ref_vals, ylabel, use_log) in zip(axes, col_specs):
        ax.set_facecolor("#e8e8e8")

        valid_mask = ~np.isnan(dec_vals) & ~np.isnan(ref_vals)
        pids_v = [p for p, m in zip(all_pids, valid_mask) if m]
        dec_v  = dec_vals[valid_mask]
        ref_v  = ref_vals[valid_mask]

        jitter = rng.uniform(-0.06, 0.06, size=len(pids_v))

        if connect_participants:
            for i in range(len(pids_v)):
                improved    = ref_v[i] <= dec_v[i]
                line_colour = IMPROVE_COLOUR if improved else WORSEN_COLOUR
                ax.plot(
                    [x_decoder + jitter[i], x_refit + jitter[i]],
                    [dec_v[i], ref_v[i]],
                    color=line_colour, lw=1.0, alpha=0.15, zorder=2,
                )

        ax.scatter(x_decoder + jitter, dec_v,
                   color=DECODER_COLOUR, s=60, zorder=3, alpha=0.4)
        ax.scatter(x_refit   + jitter, ref_v,
                   color=REFIT_COLOUR,   s=60, zorder=3, alpha=0.4)

        med_dec = np.nanmedian(dec_v)
        med_ref = np.nanmedian(ref_v)

        # for x_c, med in [(x_decoder, med_dec), (x_refit, med_ref)]:
        #     ax.plot([x_c - 0.15, x_c + 0.15], [med, med],
        #             color=MEDIAN_COLOUR, linewidth=2.5, zorder=5)

        if connect_medians:
            med_improved    = med_ref < med_dec
            med_line_colour = IMPROVE_COLOUR if med_improved else WORSEN_COLOUR
            ax.plot(
                [x_decoder, x_refit], [med_dec, med_ref],
                color=med_line_colour, lw=3.0, linestyle="-",
                alpha=1, zorder=4,
            )

        if len(pids_v) >= 4:
            try:
                _, p_val = stats.wilcoxon(dec_v, ref_v)
                ax.annotate(
                    f"Wilcoxon p = {p_val:.3f}",
                    xy=(0.95, 0.97), xycoords="axes fraction",
                    ha="right", va="top", fontsize=18,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor="grey", alpha=0.8)
                )
            except Exception:
                pass

        ax.set_xticks([x_decoder, x_refit])
        ax.set_xticklabels(["Decoder", "ReFIT"], fontsize=20)
        ax.set_xlim(0.65, 2.35)
        ax.set_ylabel(ylabel, fontsize=20)
        ax.grid(axis="y", alpha=0.5)
        # if use_log:
        #     ax.set_yscale("log")

    # ── Figure-level legend ───────────────────────────────────────────────
    legend_elements = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=DECODER_COLOUR, markersize=9, label="Decoder"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=REFIT_COLOUR,   markersize=9, label="ReFIT"),
        # Line2D([0], [0], color=MEDIAN_COLOUR, lw=2.5)
    ]
    if connect_participants:
        legend_elements += [
            Line2D([0], [0], color=IMPROVE_COLOUR, lw=1.5, label="Improved/Same"),
            Line2D([0], [0], color=WORSEN_COLOUR,  lw=1.5, label="Worsen"),
        ]
    # if connect_medians:
    #     legend_elements.append(
    #         Line2D([0], [0], color="grey", lw=2.0, linestyle="--", label="Median trend")
    #     )

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=len(legend_elements),
        fontsize=20,
        # bbox_to_anchor=(0.5, -0.04),
        frameon=True,
    )

    # plt.suptitle("Decoder vs Refit — all participants", fontsize=15, y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.subplots_adjust(wspace=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
