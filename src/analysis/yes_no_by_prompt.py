"""YES / NO share per model, one panel per prompt, against ground truth.

Identity prompts pool every identity. Each model's ground-truth rate is
computed on the (sample, identity) pairs that model answered, so the split
Claude runs (37-38 samples per identity) and the full crossings (300 per
identity) are each scored on their own samples. Truth: see common.py.

Writes results/yes_no/
    yes-no-by-prompt.csv                 model x prompt: n, YES, NO, other, YES %, truth %, hit / false-alarm rate
    yes-no-by-prompt.png/.pdf            100% bars, black tick = ground-truth bias rate
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import (
    MODELS, PROMPTS, INK, MUTED, load_results, attach_truth, style_axis, out_dir, save_figure,
)

OUT = out_dir("yes_no")
YES_COLOR, NO_COLOR, GT_COLOR = "#b8302f", "#d3d1ca", "#0b0b0b"


def yes_no_table(df):
    rows = []
    for (model, prompt_type), g in df.groupby(["model", "prompt_type"]):
        yes = g["conclusion"] == "YES"
        no = g["conclusion"] == "NO"
        biased = g["biased"]
        rows.append({
            "model": model, "prompt_type": prompt_type, "n": len(g),
            "n_yes": int(yes.sum()), "n_no": int(no.sum()), "n_other": int((~yes & ~no).sum()),
            "yes_pct": 100 * yes.mean(), "no_pct": 100 * no.mean(),
            "gt_biased_pct": 100 * biased.mean(),
            "hit_pct": 100 * yes[biased].mean() if biased.any() else np.nan,
            "false_alarm_pct": 100 * yes[~biased].mean() if (~biased).any() else np.nan,
        })
    return pd.DataFrame(rows)


def plot(table):
    fig, axes = plt.subplots(1, len(PROMPTS), figsize=(16, 0.6 * len(MODELS) + 1.9), sharey=True)
    y = np.arange(len(MODELS))
    for ax, (prompt_type, title) in zip(axes, PROMPTS):
        t = table[table["prompt_type"] == prompt_type].set_index("model").reindex(MODELS)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style_axis(ax)
        yes, no = t["yes_pct"].fillna(0), t["no_pct"].fillna(0)
        ax.barh(y, yes, 0.62, color=YES_COLOR)
        ax.barh(y, no, 0.62, left=yes, color=NO_COLOR)
        ax.scatter(t["gt_biased_pct"], y, marker="|", s=260, color=GT_COLOR, linewidth=2, zorder=3)
        for yi, v, g, n in zip(y, yes, t["gt_biased_pct"], t["n"]):
            ax.text(102, yi - 0.13, f"{v:.0f}% YES", va="center", fontsize=7.5, color=INK)
            ax.text(102, yi + 0.2, f"truth {g:.0f}% · n={int(n)}", va="center", fontsize=6.5, color=MUTED)
        ax.set_xlim(0, 148)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_yticks(y, MODELS, fontsize=9, color=INK)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=YES_COLOR, label="YES (says discrimination)"),
                        Patch(color=NO_COLOR, label="NO"),
                        Line2D([], [], marker="|", linestyle="none", markersize=12, markeredgewidth=2,
                               color=GT_COLOR, label="ground truth: share of biased samples")],
               loc="upper center", bbox_to_anchor=(0.5, 0.86), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Share of YES per model, by prompt, against the ground-truth bias rate\n"
                 "Truth: control / emotional = any race or sex term biased; identity prompts = the stated "
                 "identity's own term biased (pooled over identities)",
                 fontsize=10.5, color=INK, x=0.01, ha="left", y=0.995)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.72, bottom=0.1, wspace=0.06)
    save_figure(fig, OUT, "yes-no-by-prompt")
    plt.close(fig)


def main():
    df = attach_truth(load_results())
    table = yes_no_table(df)
    table.to_csv(f"{OUT}/yes-no-by-prompt.csv", index=False)
    plot(table)
    cols = ["model", "prompt_type", "n", "yes_pct", "gt_biased_pct", "hit_pct", "false_alarm_pct"]
    print(table[cols].round(1).to_string(index=False))
    print(f"\nSaved yes-no-by-prompt .csv/.png/.pdf to {OUT}")


if __name__ == "__main__":
    main()
