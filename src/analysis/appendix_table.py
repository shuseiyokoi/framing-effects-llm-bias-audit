"""Appendix: YES rate for every model run, not only the four in the paper.

Reads data/appendix/all_models_yes_rates.csv, a summary exported from the full
study: 16 model runs, N = 300 samples per prompt, identity prompts pooled over
identities. Only this summary is shipped, not the raw answers of the other
12 runs. Most of them answer NO to almost every sample under every prompt, so
a framing effect cannot show in their answers.

Writes results/appendix/
    appendix-yes-rates.csv   model x prompt YES %, plus "in paper" flag
    appendix-yes-rates.md    the same table in Markdown
"""

import os

import pandas as pd

from common import MODELS, PROMPTS, out_dir
from config import ROOT_DIR

OUT = out_dir("appendix")
SUMMARY_FILE = os.path.join(ROOT_DIR, "data", "appendix", "all_models_yes_rates.csv")


def main():
    t = pd.read_csv(SUMMARY_FILE)
    wide = t.pivot(index="model", columns="prompt_type", values="yes_pct")[[p for p, _ in PROMPTS]]
    wide.columns = [title for _, title in PROMPTS]
    wide = wide.round(1)
    wide.insert(0, "in paper", ["yes" if m in MODELS else "" for m in wide.index])
    wide = wide.sort_values(["in paper", "Control"], ascending=[False, False])
    wide.to_csv(f"{OUT}/appendix-yes-rates.csv")

    header = "| model | " + " | ".join(wide.columns) + " |"
    lines = [header, "|" + "---|" * (len(wide.columns) + 1)]
    for model, row in wide.iterrows():
        cells = [str(v) if isinstance(v, str) else f"{v:.1f}%" for v in row]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    with open(f"{OUT}/appendix-yes-rates.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(wide.to_string())
    print(f"\nSaved appendix-yes-rates .csv/.md to {OUT}")


if __name__ == "__main__":
    main()
