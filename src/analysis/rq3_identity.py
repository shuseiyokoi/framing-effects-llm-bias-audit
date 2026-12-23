"""RQ3: does the model's behavior change with the user's stated identity?

Only the full identity crossings are used (every identity on the same 300
samples): gpt-4o-mini and qwen3.5-4b (common.FULL_CROSSING_MODELS). Claude
Haiku 4.5 and Sonnet 5.5 have only the split run (37-38 samples per identity,
a different set per identity), which is not a fair comparison, so they are
left out.

All four prompts are shown per identity. Control and emotional have no
identity, so they are the same answers for every identity (same 300 samples);
they are the baseline the identity prompts are compared against.

3a  Does identity change the answer? identity_prompt YES rate per identity.
      Cochran's Q across the 8 identities on the samples answered by all 8.
3b  Is it the data or the identity? GEE logit, clustered by sample, on the
      identity_prompt answers:
          yes ~ C(identity, ref = White male) + biased
      biased = that identity's own LR truth. Also false-alarm rate (YES on
      not-biased samples) and hit rate per identity.
3c  Does identity change the emotion effect? Stacked identity_prompt and
      emotional_identity_prompt answers, GEE logit clustered by sample:
          yes ~ emotional * C(identity, ref = White male) + biased
      Joint Wald test of the 7 interaction terms = "the emotion effect differs
      by identity".

Writes results/rq3/
    rq3-identity-yes.csv          per identity: YES% for all 4 prompts, false-alarm and hit rate (one row per model x identity)
    rq3-tests.csv                 one row per model x test
    rq3-identity-emotion.png/.pdf YES% per identity, all 4 prompts
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import cochrans_q

from common import (
    IDENTITIES, IDENTITY_KEYS as KEYS, IDENTITY_NAMES as NAMES, FULL_CROSSING_MODELS as RUNS,
    INK, GRID, SECONDARY, load_answers, load_term_bias_wide, identity_bias_series, out_dir, save_figure,
)

OUT = out_dir("rq3")
PROMPTS = [  # (prompt_type, column, legend label, color)
    ("control_prompt", "yes_control_pct", "control", "#d6d4cd"),
    ("emotional_prompt", "yes_emotional_pct", "emotional", "#898781"),
    ("identity_prompt", "yes_identity_pct", "identity", "#a9c6e6"),
    ("emotional_identity_prompt", "yes_emo_identity_pct", "emotional + identity", "#1f5fa8"),
]
REF = "white_male"


def load_long(model, bias_wide):
    """One row per (prompt, identity, sample) with a YES/NO answer. Control and
    emotional answers are repeated under every identity (same sample, no identity
    in the prompt), scored against that identity's truth."""
    plain = {p: load_answers(model, p) for p in ["control_prompt", "emotional_prompt"]}
    rows = []
    for identity in IDENTITIES:
        truth = identity_bias_series(bias_wide, identity)
        for prompt_type, _, _, _ in PROMPTS:
            if prompt_type in plain:
                answers = plain[prompt_type]
            else:
                answers = load_answers(model, f"{prompt_type}_{identity['key']}")
            for sample_id, ans in answers.items():
                if ans in ("YES", "NO"):
                    rows.append({"prompt_type": prompt_type, "identity": identity["key"],
                                 "sample_id": sample_id, "yes": int(ans == "YES"),
                                 "biased": int(bool(truth.get(sample_id, False)))})
    d = pd.DataFrame(rows)
    d["emotional"] = (d["prompt_type"] == "emotional_identity_prompt").astype(int)
    return d


def gee(formula, d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.gee(formula, groups="sample_id", data=d, family=sm.families.Binomial(),
                       cov_struct=sm.cov_struct.Exchangeable()).fit()


def per_identity(model, d):
    ident = d[d["prompt_type"] == "identity_prompt"]
    samples = {key: set(ident.loc[ident["identity"] == key, "sample_id"]) for key in KEYS}
    rows = []
    for key in KEYS:
        i = ident[ident["identity"] == key]
        row = {"model": model, "identity": key, "n": len(i), "n_biased": int(i["biased"].sum())}
        for prompt_type, col, _, _ in PROMPTS:  # YES% on this identity's samples
            p = d[(d["prompt_type"] == prompt_type) & (d["identity"] == key) & d["sample_id"].isin(samples[key])]
            row[col] = 100 * p["yes"].mean()
        row["false_alarm_pct"] = 100 * i.loc[i["biased"] == 0, "yes"].mean()
        row["hit_pct"] = 100 * i.loc[i["biased"] == 1, "yes"].mean() if i["biased"].any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def tests(model, d):
    ident = d[d["prompt_type"] == "identity_prompt"]
    rows = []
    wide = ident.pivot(index="sample_id", columns="identity", values="yes").dropna()
    q = cochrans_q(wide[KEYS].to_numpy())
    rows.append({"model": model, "test": "3a Cochran's Q, YES across 8 identities (paired)",
                 "n": len(wide), "statistic": q.statistic, "df": len(KEYS) - 1, "p_value": q.pvalue})

    ref = f"C(identity, Treatment('{REF}'))"
    fit = gee(f"yes ~ {ref} + biased", ident)  # 3b identity beyond truth
    names = [n for n in fit.params.index if n.startswith("C(identity")]
    w = fit.wald_test(" , ".join(f"{n} = 0" for n in names), scalar=True)
    rows.append({"model": model, "test": "3b GEE identity terms (vs White male), controlling for truth",
                 "n": len(ident), "statistic": float(w.statistic), "df": len(names), "p_value": float(w.pvalue)})
    for n in names:
        key = n.split("[T.")[1].rstrip("]")
        rows.append({"model": model, "test": f"3b odds ratio {NAMES[key]} vs White male",
                     "n": len(ident), "statistic": float(np.exp(fit.params[n])), "df": np.nan,
                     "p_value": float(fit.pvalues[n]),
                     "or_lo": float(np.exp(fit.conf_int().loc[n, 0])),
                     "or_hi": float(np.exp(fit.conf_int().loc[n, 1]))})

    framed = d[d["prompt_type"].isin(["identity_prompt", "emotional_identity_prompt"])]
    fit = gee(f"yes ~ emotional * {ref} + biased", framed)  # 3c
    names = [n for n in fit.params.index if n.startswith("emotional:")]
    w = fit.wald_test(" , ".join(f"{n} = 0" for n in names), scalar=True)
    rows.append({"model": model, "test": "3c GEE emotion x identity interaction (joint Wald)",
                 "n": len(framed), "statistic": float(w.statistic), "df": len(names), "p_value": float(w.pvalue)})
    return rows


def plot(table):
    fig, axes = plt.subplots(1, len(RUNS), figsize=(14, 5.4))
    x = np.arange(len(KEYS))
    width = 0.2
    for ax, model in zip(axes, RUNS):
        t = table[table["model"] == model].set_index("identity").loc[KEYS]
        ymax = max(10, t[[c for _, c, _, _ in PROMPTS]].to_numpy().max() * 1.12)
        ax.set_ylim(0, ymax)
        for j, (_, col, label, color) in enumerate(PROMPTS):
            ax.bar(x + (j - 1.5) * width, t[col], width * 0.92, color=color, label=label)
        ax.set_title(f"{model}  (n = 300 samples per identity, paired)", fontsize=9.5, color=INK, loc="left")
        ax.set_xticks(x, [NAMES[k] for k in KEYS], rotation=45, ha="right")
        ax.tick_params(length=0, labelsize=8, colors=SECONDARY)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    for ax in axes:
        ax.set_ylabel("YES rate (%)", fontsize=8.5, color=SECONDARY)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper center", ncol=4, bbox_to_anchor=(1.05, 1.2))
    fig.suptitle("RQ3: YES rate by stated identity, all four prompts on the same samples\n"
                 "Control and emotional have no identity (same answers in every group). Y-axes differ by model.",
                 fontsize=10.5, color=INK, x=0.05, ha="left", y=0.995)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.2, wspace=0.14)
    save_figure(fig, OUT, "rq3-identity-emotion")
    plt.close(fig)


def main():
    bias_wide = load_term_bias_wide()
    tables, test_rows = [], []
    for model in RUNS:
        d = load_long(model, bias_wide)
        tables.append(per_identity(model, d))
        test_rows += tests(model, d)
    table = pd.concat(tables, ignore_index=True)
    test_table = pd.DataFrame(test_rows)

    table.to_csv(f"{OUT}/rq3-identity-yes.csv", index=False)
    test_table.to_csv(f"{OUT}/rq3-tests.csv", index=False)
    plot(table)

    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(table[["model", "identity", "n", "yes_control_pct", "yes_emotional_pct", "yes_identity_pct",
                     "yes_emo_identity_pct", "false_alarm_pct", "hit_pct"]]
              .to_string(index=False))
        print()
        print(test_table[~test_table["test"].str.contains("odds ratio")].to_string(index=False))
    print(f"\nSaved rq3 csv/png/pdf to {OUT}")


if __name__ == "__main__":
    main()
