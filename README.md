# LeanCOCONUT

> Latent Chain-of-Thought for Lean 4 Tactic Prediction  
> Hackathon: Secure Program Synthesis (Apart Research, May 2026)  
> Track 3: Spec-Driven Development & Evaluation (Vericoding)

## Overview

LeanCOCONUT trains a small Transformer with a **Coconut-style latent curriculum**
on real Mathlib4 tactic prediction data. The model learns to predict Lean 4 tactics
from proof states in two modes:

- **Stage 0 (CoT)**: Direct `state → tactic` prediction with standard cross-entropy.
- **Stage 1 (Coconut)**: Adds `<bot><eot>` latent thought tokens. Hidden state at `<bot>`
  is recirculated as a continuous embedding, enabling the model to "think" in latent space
  before outputting a tactic.

At eval time, K tactic candidates are generated per proof state:
- **CoT**: greedily decode K candidates seeded by the top-K distinct first tokens.
- **Coconut**: perturb the latent vector `h_bot` with Gaussian noise (σ=0.2) K times,
  sample a first token from the perturbed logits, greedily complete.

Pass@k is estimated using the unbiased estimator from Chen et al. (2021):
`pass@k = 1 − C(n−c, k) / C(n, k)` where n=total samples, c=correct samples.

## Results (50K train, 5 epochs — **Honest exact-match evaluation**)

Evaluated on the **full 2000-problem** test set from `leandojo-benchmark-4-random-sft`.
**Correctness = normalized string match against the gold tactic. No mock verifier.**
Labels use GPT-style shifted alignment to prevent data leakage during training.

| Metric | CoT (Stage 0) | Coconut (Stage 1, σ=0.2) |
|--------|:------------:|:-------------------------:|
| pass@1 | 0.73% | **0.81%** |
| pass@4 | 2.90% | **3.23%** |
| Diversity Gap (pass@4 − pass@1) | +2.18% | **+2.42%** |
| Problems solved (≥1 of 8 exact match) | 116/2000 | **129/2000** |

**Finding**: Coconut shows a small but consistent advantage over CoT (+0.24 pp diversity gap delta).
The gap is modest because (a) exact-match is strict — many partially-correct tactics score 0,
(b) the model is small (14M params) trained on only 5 epochs of 50K examples,
and (c) a single `<bot><eot>` slot provides limited latent "thinking" capacity.

### Honest Limitations

- **No real Lean verification**: Results measure exact string match against a single gold tactic.
  A proof state may have multiple valid tactics; these would score 0 unfairly.
- **Small model**: A 14M-parameter model is insufficient for complex Mathlib4 reasoning.
- **Single latent slot**: Only Stage 1 (one latent step) was trained; more stages likely help.
- **Conservative baselines**: CoT and Coconut both generate short (≤8 token) tactic candidates.

### Previous (Inflated) Results — What Went Wrong

An earlier evaluation reported Coconut pass@4 of 50.5%. This was caused by:
1. **Data leakage in training**: Labels were not shifted — the model learned to copy tactic
   tokens already visible in input, making training loss converge to ~0 without real learning.
2. **Mock verifier**: A whitelist of common tactics accepted any matching tactic name,
   regardless of whether it actually solved the goal.
3. **Biased evaluation subset**: Only 226/2000 "simple" problems were evaluated.

These bugs are now fixed. The numbers above are the honest results.

## Architecture

```
CoconutTransformer
├── Token embedding (wte): vocab_size × 384
├── Position embedding (wpe): 512 × 384
├── 6× TransformerEncoderLayer (384-dim, 6-head, FFN=1536, norm_first=True)
├── LayerNorm (ln_f)
└── LM head (wte weight-tied)

Total parameters: ~14M
Tokenizer: BPE, 8192 vocab, trained on Lean 4 proof states + tactics
Training data: 50K (state, tactic) pairs from leandojo-benchmark-4-random-sft (Mathlib4)
```

## Training

| Stage | Initial loss | Final loss (epoch 5) |
|-------|-------------|---------------------|
| Stage 0 (CoT) | ~9.0 | ~2.99 |
| Stage 1 (Coconut) | ~3.1 | ~2.91 |

Losses are real (not inflated by leakage) because the shifted-label fix ensures the model
never sees the tactic token it is predicting in the same forward pass.

## Installation & Reproduction

```bash
# Requires Python 3.9+
conda create -n py39 python=3.9 && conda activate py39
pip install torch transformers datasets tokenizers tqdm rich

cd lean_coconut

# Download & prepare 50K training examples from Mathlib4
python -m src.data --prepare --max-train 50000

# Train all stages (CoT + Coconut) — ~30 min on CPU
python -m src.train --all-stages --epochs 5

# Honest eval: exact match on full 2000-problem test set
python scripts/eval_honest.py --n-samples 8 --k 4 --sigma 0.2
```

## File Structure

```
lean_coconut/
├── src/
│   ├── config.py           # Hyperparameters
│   ├── data.py             # HF dataset loader (leandojo-benchmark-4-random-sft)
│   ├── tokenizer_utils.py  # BPE tokenizer for Lean syntax
│   ├── model.py            # CoconutTransformer
│   ├── dataset.py          # PyTorch Dataset — GPT-style shifted labels (no leakage)
│   ├── train.py            # Curriculum training loop
│   ├── verifier.py         # lean-dojo scaffold (mock fallback)
│   ├── cegis.py            # CEGIS proof search loop
│   ├── eval.py             # pass@k evaluation with Chen et al. estimator
│   └── analysis.py         # Diversity & logit-lens plots
├── scripts/
│   └── eval_honest.py      # Honest eval: exact match, full test set, no mock verifier
├── models/                 # Checkpoints: stage_0.pt, stage_1.pt
├── results/                # honest_eval.json
├── demo.py                 # 3-minute hackathon demo
├── SUBMISSION.md           # Concise submission summary
└── requirements.txt
```

## Key Design Decisions

1. **Shifted labels (GPT-style)**: `label[i]` = the token that position `i` should predict (= input token `i+1`).
   State positions are masked; the last state token predicts the first tactic token. This prevents the model
   from trivially copying tactic tokens already in the input context.

2. **Real data**: 50K actual Mathlib4 (state, tactic) pairs from `leandojo-benchmark-4-random-sft`.

3. **Correct pass@k**: Chen et al. (2021) unbiased estimator.

4. **Exact-match evaluation**: No mock verifier. Correctness = normalized string match vs. gold tactic.

5. **Curriculum fidelity**: `<bot><eot>` latent slots correctly placed to match Coconut paper.

## Limitations & Future Work

- **Lean verification**: Real Lean 4 verification (lean-dojo + Mathlib4 trace) would give the most accurate
  correctness signal. The infrastructure is scaffolded in `src/verifier.py`.
- **Scale**: A 14M model on 50K examples for 5 epochs is underpowered for complex tactics.
  Scaling to a pre-trained LLM (e.g., DeepSeek-Prover) would dramatically improve pass rates.
- **More latent stages**: Training Stage 2+ (two or more latent steps) may amplify diversity benefits.
- **Multi-token tactics**: Current eval greedily completes up to 8 tokens; beam search would help.

## References

- Hao et al. (2024). *Training Large Language Models to Reason in a Continuous Latent Space.* (Coconut)
- Chen et al. (2021). *Evaluating Large Language Models Trained on Code.* (pass@k estimator)
- Yang et al. (2023). *LeanDojo: Theorem Proving with Retrieval-Augmented Language Models.*
- cat-searcher/leandojo-benchmark-4-random-sft (Mathlib4 SFT dataset)
