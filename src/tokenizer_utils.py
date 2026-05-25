"""BPE tokenizer for Lean syntax."""
import json
import re
from pathlib import Path
from typing import List, Optional

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors

from .config import (
    BOS_ID,
    BOT_ID,
    DATA_DIR,
    EOS_ID,
    EOT_ID,
    PAD_ID,
    RESERVED_IDS,
    STATE_SEP_ID,
    UNK_ID,
    VOCAB_SIZE,
)

SPECIAL_TOKENS = [
    "<pad>",
    "<bot>",
    "<eot>",
    "<state_sep>",
    "<unk>",
    "<bos>",
    "<eos>",
]


def _lean_pre_tokenize(text: str) -> str:
    """Split Lean-ish text into coarse tokens before BPE."""
    text = text.replace("\n", " \\n ")
    parts = re.findall(
        r"[∀∃⊢→←≤≥≠∧∨¬]|::|\.\d+|\w+|[()[\]{}:.,;=+*^/\\-]|\s+",
        text,
    )
    return " ".join(p for p in parts if p.strip())


class LeanTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer
        self.pad_id = PAD_ID
        self.bot_id = BOT_ID
        self.eot_id = EOT_ID
        self.state_sep_id = STATE_SEP_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        text = _lean_pre_tokenize(text)
        enc = self._tok.encode(text)
        ids = enc.ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        if skip_special:
            special = {self.pad_id, self.bot_id, self.eot_id, self.state_sep_id, self.bos_id, self.eos_id}
            ids = [i for i in ids if i not in special]
        return self._tok.decode(ids)

    def save(self, path: Path) -> None:
        self._tok.save(str(path))

    @classmethod
    def load(cls, path: Path) -> "LeanTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @classmethod
    def train(cls, corpus: List[str], vocab_size: int = VOCAB_SIZE) -> "LeanTokenizer":
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            min_frequency=2,
        )
        processed = [_lean_pre_tokenize(t) for t in corpus]
        tokenizer.train_from_iterator(processed, trainer=trainer)
        tokenizer.post_processor = processors.TemplateProcessing(
            single="$A",
            pair="$A $B",
            special_tokens=[("<bos>", BOS_ID), ("<eos>", EOS_ID)],
        )
        return cls(tokenizer)


def load_or_train_tokenizer(corpus: Optional[List[str]] = None, force_retrain: bool = False) -> LeanTokenizer:
    path = DATA_DIR / "tokenizer.json"
    if path.exists() and not force_retrain:
        return LeanTokenizer.load(path)
    if corpus is None:
        raise FileNotFoundError("No tokenizer.json and no corpus provided")
    tok = LeanTokenizer.train(corpus)
    tok.save(path)
    meta = {"vocab_size": tok.vocab_size, "special_tokens": SPECIAL_TOKENS}
    (DATA_DIR / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2))
    return tok
