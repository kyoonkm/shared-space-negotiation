"""Figures in the style of the paper's fig_discussion_helps.py and fig_lone.py. Reads results/baselines/metrics.csv.
Labels name each oracle by its criterion ("best minimum", "best average"); both are always shown."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = [("sonnet", "Claude Sonnet 5.5", "#2a78d6", "o"), ("luna", "GPT-6 Luna", "#eb6834", "s"),
          ("deepseek", "DeepSeek V4.1 Flash", "#1baf7a", "^")]
SIZE = {"o": 18, "s": 15, "^": 24}
INK, GRID, SURFACE = "#000000", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "pdf.fonttype": 42, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.6})


def welfare_fig(m, out):
    """Figure 2 (left) extended: Neutral, scored on the C1 reference drafts, so the first three points are the
    published ones. B1 is built from Neutral's own drafts; the two oracles from the C1 drafts."""
    sel = m[(m.scheme == "reference") & (m.condition == "C2")]
    cols = [("opening", "Opening\nproposal"), ("final", "Final\nsetting"), ("single", "Single"), ("B1", "Majority"),
            ("O_egal", "Best\nminimum"), ("O_util", "Best\naverage")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.9), gridspec_kw={"wspace": 0.22})
    for ax, metric, ylab, ylim in ((axes[0], "egalitarian", "Minimum reflection (%)", (50, 100)),
                                   (axes[1], "utilitarian", "Average reflection (%)", (50, 100))):
        for key, label, color, marker in MODELS:
            v = sel[(sel.model == key) & (sel.metric == metric)].set_index("setting").estimate
            y = [100 * v[s] for s, _ in cols]
            ax.plot([0, 1], y[:2], color=color, lw=1.2, zorder=2)
            ax.scatter(range(len(cols)), y, s=SIZE[marker], color=color, marker=marker, edgecolor="white",
                       linewidth=0.4, zorder=3, label=label)
        ax.set_xticks(range(len(cols)), [c for _, c in cols], fontsize=6.5)
        ax.set_xlim(-0.4, len(cols) - 0.6)
        ax.axvline(2.5, color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=0)
        ax.axvline(3.5, color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=0)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, width=0.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08), handletextpad=0.2,
               columnspacing=0.8)
    save(fig, out, "fig_welfare_baselines")


def md_fig(m, out):
    """Figure 4 (right) extended: P(most disadvantaged) with (filled) and without (hollow) a lone preference.
    Each condition's own drafts, models pooled."""
    conds = [("C1", "Scaffolded"), ("C2", "Neutral"), ("C2b", "Advocacy"), ("C3", "Multi-round"), ("S2", "Held out")]
    rows = [("final", "Final setting"), ("B1", "Majority"), ("O_egal", "Best minimum"), ("O_util", "Best average")]
    sel = m[(m.scheme == "own") & (m.model == "pooled")]
    fig, ax = plt.subplots(figsize=(3.03, 3.5))
    y, ticks, labels = 0.0, [], []
    for c, name in conds:
        ax.text(-1, y - 0.15, name, ha="right", va="center", fontsize=8, fontweight="bold", clip_on=False)
        y += 0.75
        for s, lab in rows:
            v = sel[(sel.condition == c) & (sel.setting == s)].set_index("metric")
            hold, non = 100 * v.estimate["md_lone"], 100 * v.estimate["md_none"]
            ax.plot([non, hold], [y, y], color=INK, lw=0.9, zorder=2)
            ax.scatter([non], [y], s=16, color=SURFACE, edgecolor=INK, linewidth=0.8, zorder=3)
            ax.scatter([hold], [y], s=16, color=INK, edgecolor=INK, linewidth=0.8, zorder=3)
            ticks.append(y)
            labels.append(lab)
            y += 0.75
        y += 0.5
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.7, -0.75)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Occupants most disadvantaged (%)\nhollow: no lone preference; filled: holds one")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2, width=0.5)
    save(fig, out, "fig_most_disadvantaged_baselines")


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def main(out):
    out = Path(out)
    m = pd.read_csv(out / "metrics.csv")
    welfare_fig(m, out)
    md_fig(m, out)
