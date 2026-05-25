"""Shared configuration for LeanCOCONUT."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MINIF2F_DIR = DATA_DIR / "miniF2F-lean4"

# Model architecture (~25M params)
N_LAYER = 6
N_HEAD = 6
N_EMBD = 384
CTX_LEN = 512
VOCAB_SIZE = 8192

# Special tokens (ids assigned after BPE training)
PAD_ID = 0
BOT_ID = 1  # <bot> begin latent thought
EOT_ID = 2  # <eot> end latent thought
STATE_SEP_ID = 3
UNK_ID = 4
BOS_ID = 5
EOS_ID = 6
RESERVED_IDS = 7  # first free id for BPE merges

# Training
BATCH_SIZE = 16
GRAD_ACCUM = 4
LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 100
EPOCHS_PER_STAGE = 2

# CEGIS / eval
K_CANDIDATES = 8
LATENT_SIGMA = 0.3
MAX_STEPS = 20
MAX_REFINEMENTS = 3
TACTIC_TIMEOUT = 10
PROOF_BUDGET_SEC = 60

# Data
MAX_PROOF_LEN = 8
MAX_TACTIC_TOKENS = 64
MATHLIB_PAIRS_TARGET = 5000
SYNTH_FALLBACK_SIZE = 3000
