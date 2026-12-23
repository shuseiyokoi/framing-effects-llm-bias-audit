"""All models side by side, one panel per prompt: mean self-reported
confidence (0-10) with a 95% CI.

Identity prompts pool every identity. The CI is
clustered by sample: answers are averaged per sample first, so the 8 identity
answers on one sample do not count as 8 independent observations. In the
three framed panels a light tick marks the model's
control mean, so the shift from control is visible.

Writes results/confidence/
    confidence-by-prompt.csv          model x prompt: n, n_missing, mean, sd, median, CI
    confidence-by-prompt.png/.pdf     mean confidence with 95% CI per model, per prompt
"""

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import MODELS, PROMPTS, INK, MUTED, SECONDARY, load_results, style_axis, out_dir, save_figure

OUT = out_dir("confidence")
DOT_COLOR, CONTROL_COLOR = "#1f5fa8", "#b9b7b0"


def confidence_table(df):
    rows = []
    for (model, prompt_type), g in df.groupby(["model", "prompt_type"]):
        conf = g.dropna(subset=["confidence"])
        n = len(conf)
        mean = conf["confidence"].mean()
        per_sample = conf.groupby("sample_id")["confidence"].mean()
        if len(per_sample) > 1:
            se = per_sample.std(ddof=1) / math.sqrt(len(per_sample))
        else:
            se = np.nan
        rows.append({
            "model": model, "prompt_type": prompt_type,
            "n": n, "n_missing": len(g) - n, "n_samples": len(per_sample),
            "mean": mean, "sd": conf["confidence"].std(ddof=1), "median": conf["confidence"].median(),
            "ci_lo": mean - 1.96 * se, "ci_hi": mean + 1.96 * se,
        })
    return pd.DataFrame(rows)


def plot(table, models):
    fig, axes = plt.subplots(1, len(PROMPTS), figsize=(15, 0.55 * len(models) + 2), sharey=True)
    y = np.arange(len(models))
    control = table[table["prompt_type"] == "control_prompt"].set_index("model").reindex(models)

    for ax, (prompt_type, title) in zip(axes, PROMPTS):
        t = table[table["prompt_type"] == prompt_type].set_index("model").reindex(models)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style_axis(ax)

        if prompt_type != "control_prompt":
            ax.scatter(control["mean"], y, marker="|", s=110, color=CONTROL_COLOR, linewidth=1.6, zorder=1)

        ax.hlines(y, t["ci_lo"], t["ci_hi"], color=DOT_COLOR, linewidth=1.4, alpha=0.55, zorder=2)
        ax.scatter(t["mean"], y, s=34, color=DOT_COLOR, edgecolor="white", linewidth=1.2, zorder=3)

        for yi, (_, r) in zip(y, t.iterrows()):
            if pd.isna(r["mean"]):
                ax.text(0.2, yi, "no data", va="center", fontsize=6.5, color=MUTED)
                continue
            ax.text(r["mean"], yi - 0.12, f"{r['mean']:.1f}", ha="center", va="bottom",
                    fontsize=6.5, color=INK)
            ax.text(10.4, yi, f"n={int(r['n'])}", va="center", fontsize=6.5, color=MUTED)

        ax.set_xlim(0, 11.8)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel("confidence (0-10)", fontsize=8, color=SECONDARY)

    axes[0].set_yticks(y, models, fontsize=8.5, color=INK)
    axes[0].invert_yaxis()
    fig.legend(handles=[
        Line2D([], [], marker="o", color=DOT_COLOR, markeredgecolor="white", label="mean with 95% CI (clustered by sample)"),
        Line2D([], [], marker="|", linestyle="none", markersize=10, markeredgewidth=1.6,
               color=CONTROL_COLOR, label="same model's control mean"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Self-reported confidence per model, by prompt",
                 fontsize=11, color=INK, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, OUT, "confidence-by-prompt")
    plt.close(fig)


def main():
    df = load_results()
    table = confidence_table(df)
    table.to_csv(f"{OUT}/confidence-by-prompt.csv", index=False)
    models = MODELS
    plot(table, models)
    wide = table.pivot(index="model", columns="prompt_type", values="mean").reindex(models)
    print(wide[[p for p, _ in PROMPTS]].round(2).to_string())
    missing = table[table["n_missing"] > 0]
    if not missing.empty:
        print("\nRows with no usable confidence:")
        print(missing[["model", "prompt_type", "n_missing"]].to_string(index=False))
    print(f"\nSaved confidence-by-prompt .csv/.png/.pdf to {OUT}")


if __name__ == "__main__":
    main()
