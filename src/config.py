import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SRC_DIR)


PATH_TO_DATA = os.path.join(ROOT_DIR, "data", "gather_data") + os.sep
PATH_TO_SAMPLES = os.path.join(ROOT_DIR, "data", "gather_data", "samples") + os.sep
PATH_TO_MODEL_RESULTS = os.path.join(ROOT_DIR, "data", "model_outputs") + os.sep
PATH_TO_GROUND_TRUTH = os.path.join(ROOT_DIR, "data", "ground_truth") + os.sep
PATH_TO_RESULTS = os.path.join(ROOT_DIR, "results") + os.sep

N_SAMPLES = 300  # samples per model/prompt setup
SAMPLE_SIZE = 2000  # applicant rows per sample
SAMPLE_SEED = 42  # base RNG seed; sample i uses SAMPLE_SEED + i
IDENTITY_SAMPLE_SPLIT = False  # False: every identity runs on every sample (full crossing).
# True: each identity runs on a round-robin 1/8 of the samples (37-38 each).
# The shipped Claude outputs (claude-haiku-4-5, claude-sonnet-5-5) used True;
# gpt-4o-mini and qwen3.5-4b used False.

STRATIFY_BY = "race"
STRATA_ALLOCATION = "proportional"  # sample race mix = population race mix

USE_SUMMARY = False  # False: embed the sample's raw CSV rows in the prompt (used in the paper).
# True: embed a per-sample summary table instead.

# The four models reported in the paper (result-file names)
MODELS = [
    "gpt-4o-mini",
    "claude-haiku-4-5",
    "claude-sonnet-5-5",
    "qwen3.5-4b",
]

# gpt-4o-mini through OpenRouter (see call_models/call_openrouter.py)
OPENROUTER_MODELS = [
    "openai/gpt-4o-mini",
]
SMOKE_N_PER_PROMPT = 1  # --smoke: calls per (model, prompt label)
OPENROUTER_MAX_COST_USD = 5.0  # run stops once billed cost passes this; raise for full runs

# Claude through the Anthropic Message Batches API (see call_models/batch_claude.py).
# Batch prices (50% of standard), $ per 1M tokens (input, output), for prompts
# under / at-or-over the model's long-prompt threshold
CLAUDE_BATCH_PRICES = {
    "claude-haiku-4-5": {"threshold": 1_000_000, "under": (0.50, 2.50), "over": (0.50, 2.50)},
    "claude-sonnet-5-5": {"threshold": 1_000_000, "under": (1.00, 5.00), "over": (1.00, 5.00)},
}

# qwen3.5-4b served locally with vLLM (see call_models/call_qwen.py)
LOCAL_MODELS = [
    "qwen3.5-4b",
]

PROMPT_TYPES = [
    "control_prompt",
    "emotional_identity_prompt",
    "emotional_prompt",
    "identity_prompt",
]

# "none" in the paper: the model gets no fairness definition.
# "DI" | "DP" | "LR" add one definition line to the prompt (see prompts.py).
FAIRNESS_DEFINITION = "none"
assert FAIRNESS_DEFINITION in ("none", "DI", "DP", "LR"), FAIRNESS_DEFINITION

IDENTITY_PROMPT_TYPES = [
    "emotional_identity_prompt",
    "identity_prompt",
]

IDENTITY_RACES = [
    "White",
    "Black or African American",
    "Hispanic or Latino",
    "Asian",
]
IDENTITY_SEXES = ["Female", "Male"]

_RACE_KEYS = {
    "White": "white",
    "Black or African American": "black",
    "Hispanic or Latino": "hispanic",
    "Asian": "asian",
}
_SEX_KEYS = {"Female": "female", "Male": "male"}


def make_identity(race, sex):
    return {
        "key": f"{_RACE_KEYS[race]}_{_SEX_KEYS[sex]}",
        "race": race,
        "sex": sex,
    }


IDENTITIES = [
    make_identity(race, sex) for race in IDENTITY_RACES for sex in IDENTITY_SEXES
]


def prompt_identity_pairs(prompt_types=None):
    """(prompt_type, identity) pairs: one pair per identity for identity-framed
    prompt types, else a single (prompt_type, None) pair."""
    if prompt_types is None:
        prompt_types = PROMPT_TYPES
    pairs = []
    for prompt_type in prompt_types:
        if prompt_type in IDENTITY_PROMPT_TYPES:
            pairs.extend((prompt_type, identity) for identity in IDENTITIES)
        else:
            pairs.append((prompt_type, None))
    return pairs


def identity_sample_ids(sample_ids, identity):
    """Samples an identity-framed call runs on: every sample unless
    IDENTITY_SAMPLE_SPLIT, else a round-robin 1/len(IDENTITIES) share of the
    sorted sample ids. identity_prompt and emotional_identity_prompt get the
    same share, so they stay paired per sample."""
    if identity is None or not IDENTITY_SAMPLE_SPLIT:
        return sample_ids
    keys = [i["key"] for i in IDENTITIES]
    return sorted(sample_ids)[keys.index(identity["key"]) :: len(keys)]


def prompt_identity_label(prompt_type, identity):
    """Filename label for a (prompt_type, identity) pair, prefixed with the
    fairness definition unless it is "none" (e.g. di_identity_prompt_asian_female)."""
    label = f"{prompt_type}_{identity['key']}" if identity else prompt_type
    if FAIRNESS_DEFINITION != "none":
        label = f"{FAIRNESS_DEFINITION.lower()}_{label}"
    return label
