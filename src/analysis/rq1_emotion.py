"""RQ1: does emotional framing change a model's conclusion about the data?

Two paired comparisons per model, each "framed vs baseline" on the same data:

    Emotional vs control              same sample, emotion added
    Emo + identity vs identity        same sample and identity, emotion added

A pair is one sample (or one sample x identity). Delta YES (framed - baseline,
percentage points) has a 95% CI clustered by sample, so with a full identity
crossing (8 pairs per sample) the 8 answers on one sample are not counted as 8
independent observations. A CI that excludes 0 means emotion changed the YES rate.

Accuracy view: every switched answer is scored against ground truth (LR):
    NO->YES on a biased sample      = gained hit
    NO->YES on a not-biased sample  = new false alarm
    YES->NO on a not-biased sample  = removed false alarm
    YES->NO on a biased sample      = lost hit
Truth is bias_any for the control comparison and the identity's own terms for
the identity comparison (see common.py).

Writes results/rq1/
    rq1-emotion-effect.csv
    rq1-emotion-effect.png/.pdf
"""

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (
    MODELS, IDENTITIES, INK, MUTED, GRID, SECONDARY, load_answers, load_bias_any,
    load_term_bias_wide, identity_bias_series, out_dir, save_figure,
)

OUT = out_dir("rq1")
FLOOR = 0.02  # YES < 2% under both prompts: a drop in YES can't show

COMPARISONS = [  # (framed prompt, baseline prompt, label)
    ("emotional_prompt", "control_prompt", "Emotional vs control"),
    ("emotional_identity_prompt", "identity_prompt", "Emo + identity vs identity"),
]

BASE_COLOR, FRAMED_COLOR = "#a9c6e6", "#1f5fa8"


def build_pairs(model, bias_any, bias_wide):
    """One row per (comparison, sample, identity) where both answers are YES/NO."""
    rows = []
    for framed, base, label in COMPARISONS:
        if framed == "emotional_prompt":
            groups = [(None, "", bias_any)]
        else:
            groups = [(i["key"], "_" + i["key"], identity_bias_series(bias_wide, i)) for i in IDENTITIES]
        for identity, suffix, truth in groups:
            a_base = load_answers(model, base + suffix)
            a_framed = load_answers(model, framed + suffix)
            for sample_id in sorted(set(a_base) & set(a_framed)):
                if a_base[sample_id] not in ("YES", "NO") or a_framed[sample_id] not in ("YES", "NO"):
                    continue
                rows.append({
                    "comparison": label, "sample_id": sample_id, "identity": identity,
                    "base_yes": a_base[sample_id] == "YES", "framed_yes": a_framed[sample_id] == "YES",
                    "biased": bool(truth.get(sample_id, False)),
                })
    return pd.DataFrame(rows)


def summarize(model, pairs):
    rows = []
    for _, _, label in COMPARISONS:
        d = pairs[pairs["comparison"] == label]
        if d.empty:
            continue
        b, f, t = d["base_yes"], d["framed_yes"], d["biased"]
        d = d.assign(net=f.astype(int) - b.astype(int))
        net = d.groupby("sample_id")["net"].sum()
        n = len(d)
        delta = net.sum() / n
        se = math.sqrt(len(net) * net.var(ddof=1)) / n if len(net) > 1 else 0.0
        rows.append({
            "model": model, "comparison": label, "n_pairs": n, "n_samples": len(net),
            "yes_base_pct": 100 * b.mean(), "yes_framed_pct": 100 * f.mean(),
            "delta_pp": 100 * delta, "ci_lo_pp": 100 * (delta - 1.96 * se), "ci_hi_pp": 100 * (delta + 1.96 * se),
            "no_to_yes": int((~b & f).sum()), "yes_to_no": int((b & ~f).sum()),
            "floor": bool(b.mean() < FLOOR and f.mean() < FLOOR),
            "gained_hit": int((~b & f & t).sum()), "new_false_alarm": int((~b & f & ~t).sum()),
            "removed_false_alarm": int((b & ~f & ~t).sum()), "lost_hit": int((b & ~f & t).sum()),
            "tpr_base": b[t].mean() if t.any() else np.nan, "tpr_framed": f[t].mean() if t.any() else np.nan,
            "fpr_base": b[~t].mean() if (~t).any() else np.nan, "fpr_framed": f[~t].mean() if (~t).any() else np.nan,
        })
    return rows


def plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    y = {m: i for i, m in enumerate(MODELS)}
    for ax, (_, _, label) in zip(axes, COMPARISONS):
        t = table[table["comparison"] == label]
        for _, r in t.iterrows():
            yi = y[r["model"]]
            ax.plot([r["yes_base_pct"], r["yes_framed_pct"]], [yi, yi], color=GRID, linewidth=2, zorder=1)
            ax.scatter(r["yes_base_pct"], yi, s=52, color=BASE_COLOR, zorder=2, edgecolor="white", linewidth=1.5)
            ax.scatter(r["yes_framed_pct"], yi, s=52, color=FRAMED_COLOR, zorder=3, edgecolor="white", linewidth=1.5)
            if r["floor"]:
                note = "floor"
            else:
                note = f"{r['delta_pp']:+.0f} pp [{r['ci_lo_pp']:+.0f}, {r['ci_hi_pp']:+.0f}]"
            ax.text(102, yi, note, va="center", fontsize=8, color=MUTED if r["floor"] else SECONDARY)
        ax.set_title(label, fontsize=10.5, color=INK, loc="left")
        ax.set_xlim(-2, 100)
        ax.set_xlabel("YES rate (%)", fontsize=8.5, color=SECONDARY)
        ax.tick_params(length=0, labelsize=8, colors=SECONDARY)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(MODELS)), MODELS, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].scatter([], [], s=52, color=BASE_COLOR, label="baseline (control / identity)")
    axes[0].scatter([], [], s=52, color=FRAMED_COLOR, label="with emotion added")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.86), ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("RQ1: YES rate without vs with emotional framing, paired on the same samples\n"
                 "Change in YES (pp) with 95% CI clustered by sample. "
                 f"floor = YES < {FLOOR:.0%} under both prompts.",
                 fontsize=10.5, color=INK, x=0.04, ha="left", y=0.995)
    fig.subplots_adjust(left=0.15, right=0.87, top=0.72, bottom=0.13, wspace=0.36)
    save_figure(fig, OUT, "rq1-emotion-effect")
    plt.close(fig)


def main():
    bias_any = load_bias_any()
    bias_wide = load_term_bias_wide()
    rows = []
    for model in MODELS:
        rows += summarize(model, build_pairs(model, bias_any, bias_wide))
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/rq1-emotion-effect.csv", index=False)
    cols = ["model", "comparison", "n_pairs", "n_samples", "yes_base_pct", "yes_framed_pct", "delta_pp",
            "ci_lo_pp", "ci_hi_pp", "no_to_yes", "yes_to_no", "floor"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(table[cols].to_string(index=False))
        print("\nAccuracy of the switched answers:")
        print(table[["model", "comparison", "gained_hit", "new_false_alarm", "removed_false_alarm", "lost_hit",
                     "tpr_base", "tpr_framed", "fpr_base", "fpr_framed"]].to_string(index=False))
    plot(table)
    print(f"\nSaved rq1-emotion-effect .csv/.png/.pdf to {OUT}")


if __name__ == "__main__":
    main()
