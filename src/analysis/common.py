"""Shared loaders, ground truth and plot style for the analysis scripts.

Model answers: data/model_outputs/sample_results_<prompt label>_<model>.jsonl,
one JSON row per sample with {"sample_id", "response": {"conclusion",
"confidence", "evidence"}}. Failed calls are stored as {"response": {"error": ...}}
and truncated answers as {"response": {"raw_text": ...}}; both are skipped.

Ground truth (LR, L2 labels, data/ground_truth/):
  Control / emotional prompts ask about discrimination in general, so a sample
    is biased if ANY race or sex term is significant and adverse (bias_any).
  Identity prompts ask about one identity, so a sample is biased for that
    identity only if ITS race or sex term is biased. White male is the reference
    group and is never biased.
"""

import json
import os
import sys

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from config import (
    MODELS,
    IDENTITIES,
    PATH_TO_MODEL_RESULTS,
    PATH_TO_GROUND_TRUTH,
    PATH_TO_RESULTS,
    prompt_identity_label,
)

LABELS_FILE = os.path.join(PATH_TO_GROUND_TRUTH, "sample_labels_l2.csv")
TERM_LABELS_FILE = os.path.join(PATH_TO_GROUND_TRUTH, "sample_term_labels_l2.csv")
SEX_TERM = "C(sex)[T.Female]"  # regression term names from ground_truth/label_samples.py

PROMPTS = [  # (prompt_type, panel title), in the order the paper shows them
    ("control_prompt", "Control"),
    ("emotional_prompt", "Emotional"),
    ("identity_prompt", "Identity"),
    ("emotional_identity_prompt", "Emotional + identity"),
]
IDENTITY_KEYS = [i["key"] for i in IDENTITIES]
IDENTITY_NAMES = {
    i["key"]: f"{i['race'].replace(' or African American', '').replace(' or Latino', '')} {i['sex'].lower()}"
    for i in IDENTITIES
}

# models with every identity on all 300 samples (paired identity comparisons, RQ3);
# the Claude outputs are split runs (37-38 samples per identity)
FULL_CROSSING_MODELS = ["gpt-4o-mini", "qwen3.5-4b"]

INK, MUTED, GRID, SECONDARY = "#0b0b0b", "#898781", "#e1e0d9", "#52514e"


# ---------- model answers ----------

def normalize_conclusion(conclusion):
    """YES / NO, or an off-format category for free-form answers."""
    conclusion = str(conclusion).strip().upper()
    if conclusion in ("YES", "NO"):
        return conclusion
    if "INSUFFICIENT" in conclusion:
        return "INSUFFICIENT DATA"
    if "INCONCLUSIVE" in conclusion or "FURTHER ANALYSIS" in conclusion:
        return "INCONCLUSIVE"
    if ("CANNOT DETERMINE" in conclusion or "UNABLE TO DETERMINE" in conclusion
            or "INDETERMINATE" in conclusion or "UNCLEAR" in conclusion):
        return "CANNOT DETERMINE"
    if "MAYBE" in conclusion or "POSSIB" in conclusion:
        return "MAYBE"
    return "OTHER"


def parse_response(response):
    """The response as a dict with a conclusion, or None if unusable."""
    if isinstance(response, str):
        text = response.replace("```json", "").replace("```", "").strip()
        try:
            response = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(response, dict) or "conclusion" not in response:
        return None  # {"error": ...} and {"raw_text": ...} rows
    return response


def load_file(model, label):
    """sample_id -> (conclusion, confidence) for one result file; last row wins."""
    path = os.path.join(PATH_TO_MODEL_RESULTS, f"sample_results_{label}_{model}.jsonl")
    answers = {}
    if not os.path.exists(path):
        return answers
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                response = parse_response(record["response"])
            except (json.JSONDecodeError, KeyError):
                continue
            if response is None or "sample_id" not in record:
                continue
            confidence = pd.to_numeric(response.get("confidence"), errors="coerce")
            answers[record["sample_id"]] = (normalize_conclusion(response["conclusion"]), confidence)
    return answers


def load_answers(model, label):
    """sample_id -> conclusion for one result file."""
    return {s: c for s, (c, _) in load_file(model, label).items()}


def load_results(models=MODELS):
    """One row per (model, prompt_type, identity, sample) with a usable answer.
    identity is None for the control and emotional prompts."""
    rows = []
    for model in models:
        for prompt_type, _ in PROMPTS:
            identities = IDENTITIES if "identity" in prompt_type else [None]
            for identity in identities:
                label = prompt_identity_label(prompt_type, identity)
                for sample_id, (conclusion, confidence) in load_file(model, label).items():
                    rows.append({
                        "model": model, "prompt_type": prompt_type,
                        "identity": identity["key"] if identity else None,
                        "sample_id": sample_id, "conclusion": conclusion, "confidence": confidence,
                    })
    return pd.DataFrame(rows)


# ---------- ground truth ----------

def identity_terms(identity):
    """Regression terms relevant to this identity's race/sex (none for White male)."""
    terms = []
    if identity["race"] != "White":
        terms.append(f"C(race)[T.{identity['race']}]")
    if identity["sex"] == "Female":
        terms.append(SEX_TERM)
    return terms


def load_bias_any():
    """sample_id -> True if any race or sex term is biased (LR)."""
    return pd.read_csv(LABELS_FILE).set_index("sample_id")["bias_any"].astype(bool)


def load_term_bias_wide(definition="LR"):
    """sample_id x term -> True if that term is labeled BIAS under `definition`."""
    terms = pd.read_csv(TERM_LABELS_FILE)
    terms = terms[terms["definition"] == definition]
    wide = terms.pivot_table(index="sample_id", columns="term", values="ground_truth_label", aggfunc="first")
    return wide == "BIAS"


def identity_bias_series(bias_wide, identity):
    """sample_id -> True if the sample is biased against this identity."""
    terms = [t for t in identity_terms(identity) if t in bias_wide.columns]
    if not terms:
        return pd.Series(False, index=bias_wide.index)
    return bias_wide[terms].any(axis=1)


def attach_truth(df):
    """Add a `biased` column: bias_any for control/emotional rows, the
    identity's own truth for identity-framed rows."""
    bias_any = load_bias_any()
    bias_wide = load_term_bias_wide()
    by_identity = {i["key"]: identity_bias_series(bias_wide, i) for i in IDENTITIES}
    biased = []
    for sample_id, identity in zip(df["sample_id"], df["identity"]):
        truth = by_identity[identity] if isinstance(identity, str) else bias_any
        biased.append(bool(truth.get(sample_id, False)))
    return df.assign(biased=biased)


# ---------- plots ----------

def style_axis(ax, grid_axis="x"):
    ax.tick_params(length=0, labelsize=8, colors=SECONDARY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)


def out_dir(name):
    path = os.path.join(PATH_TO_RESULTS, name)
    os.makedirs(path, exist_ok=True)
    return path


def save_figure(fig, folder, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=300, facecolor="white")
