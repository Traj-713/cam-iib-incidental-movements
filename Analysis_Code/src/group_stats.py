"""
Naive vs suspicious statistics. The participant is the unit of replication.

plot_progression_anova : do the groups change differently over the 5 trials?
mann_whitney_groups    : do the groups differ overall?

Both use two measures:
    delta : accumulated error, decoder trial minus the baseline trial after it (px)
    stuck : stuck proportion in decoder trials
Stuck targets are included in accumulated error.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

DECODER_IDS  = [6, 8, 10, 12, 14]
BASELINE_IDS = [7, 9, 11, 13, 15]
GROUPS       = ["naive", "suspicious"]
COLOURS      = {"naive": "darkgreen", "suspicious": "darkviolet"}
LABELS       = {"delta": "Accumulated error,\ndecoder - baseline (px)",
                "stuck": "Stuck proportion"}


def per_participant_table(naive_data, suspicious_data, metric="accumulated_error",
                          target_key="targets", agg=np.median):
    """One row per participant x trial, with columns delta and stuck."""
    shared = set(naive_data) & set(suspicious_data)
    if shared:
        raise ValueError(f"Participants in both groups: {sorted(shared)}")

    base_ids = [p.get("metadata", {}).get("base_id", pid)
                for d in (naive_data, suspicious_data) for pid, p in d.items()]
    repeats = sorted({b for b in base_ids if base_ids.count(b) > 1})
    if repeats:
        print(f"WARNING: more than one session for {repeats}; "
              "these are not independent, so keep one session per person.")

    def _trial_values(p, tid):
        targs = [t for tr in p.get("trials", []) if tr.get("trial_id") == tid
                 for t in tr.get(target_key, [])]
        vals  = [t.get("metrics", {}).get(metric, np.nan) for t in targs]
        vals  = [v for v in vals if not np.isnan(v)]
        stuck = [bool(t.get("flags", {}).get("stuck")) for t in targs]
        n_stuck_nan = sum(s and np.isnan(t.get("metrics", {}).get(metric, np.nan))
                          for s, t in zip(stuck, targs))
        return (agg(vals) if vals else np.nan,
                np.mean(stuck) if stuck else np.nan, n_stuck_nan)

    rows, dropped = [], 0
    for group, data in zip(GROUPS, (naive_data, suspicious_data)):
        for pid, p in data.items():
            for i, (d, b) in enumerate(zip(DECODER_IDS, BASELINE_IDS), start=1):
                dec, stuck, n1 = _trial_values(p, d)
                base, _, n2    = _trial_values(p, b)
                dropped += n1 + n2
                rows.append(dict(pid=pid, group=group, trial=i,
                                 delta=dec - base, stuck=stuck))
    if dropped:
        print(f"WARNING: {dropped} stuck targets have NaN {metric} and were left out. "
              "Rebuild and reload the dataset.")
    return pd.DataFrame(rows)


def _mixed_anova(df, dv):
    """2 (group) x 5 (trial) mixed ANOVA. Returns (table, complete-case data)."""
    wide = df.pivot(index=["group", "pid"], columns="trial", values=dv).dropna()
    Y    = wide.to_numpy()
    g    = wide.index.get_level_values("group").to_numpy()
    n    = np.array([(g == l).sum() for l in GROUPS])
    if n.min() < 2:
        raise ValueError(f"Too few complete participants for {dv}: {dict(zip(GROUPS, n))}")
    N, k, a = len(Y), Y.shape[1], len(GROUPS)

    subj   = Y.mean(axis=1)
    cells  = np.array([Y[g == l].mean(axis=0) for l in GROUPS])
    gmeans = cells.mean(axis=1)
    tmeans = Y.mean(axis=0)
    grand  = Y.mean()

    # Between participants
    ss_group = k * np.sum(n * (gmeans - grand) ** 2)
    ss_subj  = k * sum(np.sum((subj[g == l] - m) ** 2) for l, m in zip(GROUPS, gmeans))
    # Within participants
    ss_trial = N * np.sum((tmeans - grand) ** 2)
    ss_inter = np.sum(n[:, None] * (cells - gmeans[:, None] - tmeans + grand) ** 2)
    resid    = np.vstack([Y[g == l] - subj[g == l][:, None] - c + m
                          for l, c, m in zip(GROUPS, cells, gmeans)])
    ss_err   = np.sum(resid ** 2)

    # Greenhouse-Geisser correction for the within-participant effects
    S   = resid.T @ resid
    eps = np.trace(S) ** 2 / ((k - 1) * np.sum(S ** 2))

    rows = []
    for name, ss, d1, ss_e, d2, e in [
        ("group",         ss_group, a - 1,             ss_subj, N - a,             1.0),
        ("trial",         ss_trial, k - 1,             ss_err,  (N - a) * (k - 1), eps),
        ("group x trial", ss_inter, (a - 1) * (k - 1), ss_err,  (N - a) * (k - 1), eps),
    ]:
        F = (ss / d1) / (ss_e / d2)
        rows.append(dict(measure=dv, effect=name, F=F, df1=d1 * e, df2=d2 * e,
                         p=stats.f.sf(F, d1 * e, d2 * e),
                         partial_eta2=ss / (ss + ss_e)))
    return pd.DataFrame(rows), wide


def plot_progression_anova(naive_data, suspicious_data, metric="accumulated_error",
                           target_key="targets", agg=np.median, savepath=None):
    """
    Mixed ANOVA and a progression plot for each measure.
    Points are means across participants with 95% CIs; faint lines are individuals.
    Returns the ANOVA table.
    """
    df, tables = per_participant_table(naive_data, suspicious_data, metric, target_key, agg), []

    for dv in ["delta", "stuck"]:
        tab, wide = _mixed_anova(df, dv)
        tables.append(tab)

        fig, ax = plt.subplots(figsize=(7, 5))
        for j, group in enumerate(GROUPS):
            Y  = wide.loc[group].to_numpy()
            n  = len(Y)
            x  = np.arange(1, Y.shape[1] + 1) + (j - 0.5) * 0.12
            ci = stats.t.ppf(0.975, n - 1) * Y.std(axis=0, ddof=1) / np.sqrt(n)
            ax.plot(x, Y.T, color=COLOURS[group], lw=0.8, alpha=0.2)
            ax.errorbar(x, Y.mean(axis=0), yerr=ci, color=COLOURS[group], lw=2.5,
                        marker="o", markersize=8, capsize=4, capthick=1.5, elinewidth=1.5,
                        label=f"{group.capitalize()} (n={n})")
        if dv == "delta":
            ax.axhline(0, color="grey", lw=1, linestyle=":")
        else:
            ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Decoder trial")
        ax.set_ylabel(LABELS[dv] if metric == "accumulated_error" or dv == "stuck"
                      else f"{metric},\ndecoder - baseline")
        ax.set_xticks(range(1, len(DECODER_IDS) + 1))
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        if savepath:
            fig.savefig(f"{savepath}_{dv}.png", dpi=300, bbox_inches="tight")
        plt.show()

    result = pd.concat(tables, ignore_index=True)
    print("Mixed ANOVA (trial and interaction are Greenhouse-Geisser corrected)")
    print(result.round(4).to_string(index=False))
    return result


def mann_whitney_groups(naive_data, suspicious_data, metric="accumulated_error",
                        target_key="targets", agg=np.median):
    """
    Two-sided Mann-Whitney U on one value per participant (mean over the trials).
    effect_size is rank-biserial: positive = higher (worse) in suspicious.
    """
    df, rows = per_participant_table(naive_data, suspicious_data, metric, target_key, agg), []
    for dv in ["delta", "stuck"]:
        per_person = df.groupby(["group", "pid"])[dv].mean().dropna()
        naive, sus = per_person["naive"], per_person["suspicious"]
        U, p = stats.mannwhitneyu(naive, sus, alternative="two-sided")
        rows.append(dict(measure=dv,
                         naive_median=naive.median(), naive_n=len(naive),
                         suspicious_median=sus.median(), suspicious_n=len(sus),
                         U=U, p=p, effect_size=1 - 2 * U / (len(naive) * len(sus))))
    result = pd.DataFrame(rows)
    print("Mann-Whitney U, two-sided, uncorrected p")
    print(result.round(4).to_string(index=False))
    return result


def movement_variance_anova(naive_data, suspicious_data, body_parts=None, savepath=None):
    """
    Movement variance: decoder trial relative to the baseline trial after it.

    Works on log10(decoder / baseline) per participant and trial, matching the
    log scale of plot_movement_variance_summary. Results are shown as fold
    changes: 1 = same as baseline, 2 = twice the variance.
    Run append_movement_variance_to_trials() on every participant first.
    Returns (ANOVA table, group tests table).
    """
    shared = set(naive_data) & set(suspicious_data)
    if shared:
        raise ValueError(f"Participants in both groups: {sorted(shared)}")

    def _log_variance(p, tid):
        for trial in p.get("trials", []):
            if trial.get("trial_id") != tid:
                continue
            by_part = trial.get("metrics", {}).get("movement_variance_by_bodypart") or {}
            parts   = by_part.keys() if body_parts is None else body_parts
            missing = [b for b in parts if b not in by_part]
            if by_part and missing:
                raise ValueError(f"Body parts not found: {missing}. Available: {sorted(by_part)}")
            vals = np.array([by_part[b] for b in parts if by_part.get(b) is not None], dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals) and vals.mean() > 0:
                return np.log10(vals.mean())
        return np.nan

    rows = []
    for group, data in zip(GROUPS, (naive_data, suspicious_data)):
        for pid, p in data.items():
            for i, (d, b) in enumerate(zip(DECODER_IDS, BASELINE_IDS), start=1):
                rows.append(dict(pid=pid, group=group, trial=i,
                                 log_ratio=_log_variance(p, d) - _log_variance(p, b)))
    df = pd.DataFrame(rows)
    if df["log_ratio"].isna().all():
        raise ValueError("No movement variance found. "
                         "Run append_movement_variance_to_trials() on each participant first.")

    # One value per participant
    per_person = df.groupby(["group", "pid"])["log_ratio"].mean().dropna()
    naive, sus = per_person["naive"], per_person["suspicious"]
    W, p_w = stats.wilcoxon(per_person)
    U, p_u = stats.mannwhitneyu(naive, sus, alternative="two-sided")
    tests = pd.DataFrame([
        dict(test="decoder vs baseline, everyone (Wilcoxon)", statistic=W, p=p_w),
        dict(test="naive vs suspicious (Mann-Whitney)",       statistic=U, p=p_u),
    ])
    print("Median fold change in movement variance, decoder / baseline")
    for name, v in [("everyone", per_person), ("naive", naive), ("suspicious", sus)]:
        print(f"  {name:<11} {10 ** v.median():.2f}x (n={len(v)})")
    print(f"  effect size, naive vs suspicious: {1 - 2 * U / (len(naive) * len(sus)):.2f} "
          "(positive = larger in suspicious)\n")
    print(tests.round(4).to_string(index=False))

    table, wide = _mixed_anova(df, "log_ratio")
    print("\nMixed ANOVA (trial and interaction are Greenhouse-Geisser corrected)")
    print(table.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 5))
    for j, group in enumerate(GROUPS):
        Y  = wide.loc[group].to_numpy()
        n  = len(Y)
        m  = Y.mean(axis=0)
        x  = np.arange(1, Y.shape[1] + 1) + (j - 0.5) * 0.12
        ci = stats.t.ppf(0.975, n - 1) * Y.std(axis=0, ddof=1) / np.sqrt(n)
        ax.plot(x, 10 ** Y.T, color=COLOURS[group], lw=0.8, alpha=0.2)
        ax.errorbar(x, 10 ** m, yerr=[10 ** m - 10 ** (m - ci), 10 ** (m + ci) - 10 ** m],
                    color=COLOURS[group], lw=2.5, marker="o", markersize=8,
                    capsize=4, capthick=1.5, elinewidth=1.5,
                    label=f"{group.capitalize()} (n={n})")
    ax.axhline(1, color="grey", lw=1, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel("Decoder trial")
    ax.set_ylabel("Movement variance,\ndecoder / baseline (log scale)")
    ax.set_xticks(range(1, len(DECODER_IDS) + 1))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if savepath:
        fig.savefig(f"{savepath}.png", dpi=300, bbox_inches="tight")
    plt.show()
    return table, tests