"""PyTorch dataset for Coconut curriculum training."""
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .config import BOT_ID, CTX_LEN, EOT_ID
from .tokenizer_utils import LeanTokenizer


def build_coconut_sequence(
    tokenizer: LeanTokenizer,
    proof_states: List[str],
    tactics: List[str],
    stage: int,
    max_len: int = CTX_LEN,
) -> Dict[str, torch.Tensor]:
    """
    Stage k: first k tactics go latent; predict tactics[k:].
    Input: [state_0] <bot> <eot> ... (k times) [tactic_{k+1}...]
    Labels: -100 everywhere except tactic tokens to predict.
    """
    state_text = proof_states[0] if proof_states else ""
    ids = tokenizer.encode(state_text, add_bos=True)

    bot_positions = []
    for _ in range(stage):
        bot_positions.append(len(ids))
        ids.append(BOT_ID)
        ids.append(EOT_ID)

    label_ids = [-100] * len(ids)

    start_predict = stage
    for tac in tactics[start_predict:]:
        tac_ids = tokenizer.encode(tac, add_bos=False, add_eos=False)
        for tid in tac_ids:
            ids.append(tid)
            label_ids.append(tid)
        ids.append(tokenizer.eos_id)
        label_ids.append(tokenizer.eos_id)

    if len(ids) > max_len:
        ids = ids[:max_len]
        label_ids = label_ids[:max_len]
        bot_positions = [p for p in bot_positions if p < max_len]

    pad_len = max_len - len(ids)
    ids = ids + [0] * pad_len
    label_ids = label_ids + [-100] * pad_len

    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(label_ids, dtype=torch.long),
        "bot_positions": bot_positions,
        "stage": stage,
    }


def build_standard_sequence(
    tokenizer: LeanTokenizer,
    proof_states: List[str],
    tactics: List[str],
    max_len: int = CTX_LEN,
) -> Dict[str, torch.Tensor]:
    """Stage 0: predict first tactic from state."""
    state_text = proof_states[0] if proof_states else ""
    ids = tokenizer.encode(state_text, add_bos=True)
    label_ids = [-100] * len(ids)

    if tactics:
        tac_ids = tokenizer.encode(tactics[0], add_bos=False, add_eos=False)
        for tid in tac_ids:
            ids.append(tid)
            label_ids.append(tid)
        ids.append(tokenizer.eos_id)
        label_ids.append(tokenizer.eos_id)

    if len(ids) > max_len:
        ids = ids[:max_len]
        label_ids = label_ids[:max_len]

    pad_len = max_len - len(ids)
    ids = ids + [0] * pad_len
    label_ids = label_ids + [-100] * pad_len

    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(label_ids, dtype=torch.long),
        "bot_positions": [],
        "stage": 0,
    }


class ProofDataset(Dataset):
    def __init__(
        self,
        examples: List[Dict[str, Any]],
        tokenizer: LeanTokenizer,
        stage: int = 0,
        min_length: int = 1,
    ):
        self.tokenizer = tokenizer
        self.stage = stage
        self.examples = [ex for ex in examples if ex.get("length", 0) >= min_length]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        if self.stage == 0:
            return build_standard_sequence(
                self.tokenizer,
                ex.get("proof_states", []),
                ex.get("tactics", []),
            )
        return build_coconut_sequence(
            self.tokenizer,
            ex.get("proof_states", []),
            ex.get("tactics", []),
            stage=self.stage,
        )


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    input_ids = torch.stack([b["input_ids"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    bot_positions = [b["bot_positions"] for b in batch]
    stages = [b["stage"] for b in batch]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "bot_positions": bot_positions,
        "stages": stages,
    }
