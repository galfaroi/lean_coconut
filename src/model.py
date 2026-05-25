#!/usr/bin/env python3
"""CoconutTransformer: ~25M param transformer with latent recirculation."""
import argparse
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import BOT_ID, CTX_LEN, EOT_ID, N_EMBD, N_HEAD, N_LAYER, VOCAB_SIZE


class CoconutTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        n_layer: int = N_LAYER,
        n_head: int = N_HEAD,
        n_embd: int = N_EMBD,
        ctx_len: int = CTX_LEN,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.ctx_len = ctx_len
        self.bot_id = BOT_ID
        self.eot_id = EOT_ID

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(ctx_len, n_embd)
        self.drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_embd,
            nhead=n_head,
            dim_feedforward=4 * n_embd,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def _pos_ids(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.arange(seq_len, device=device).unsqueeze(0)

    def _encode_block(self, embeds: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        B, T, C = embeds.shape
        pos = self._pos_ids(T, embeds.device)
        x = self.drop(embeds + self.wpe(pos))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=embeds.device)
        if use_checkpoint and self.training:
            def _fwd(inp):
                return self.transformer(inp, mask=mask, is_causal=True)

            x = checkpoint(_fwd, x, use_reentrant=False)
        else:
            x = self.transformer(x, mask=mask, is_causal=True)
        return self.ln_f(x)

    def forward_standard(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        embeds = self.wte(input_ids)
        hidden = self._encode_block(embeds, use_checkpoint=True)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def forward_coconut(
        self,
        input_ids: torch.Tensor,
        latent_positions: List[int],
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Recirculate hidden states at <bot> positions into following positions.
        latent_positions: indices of <bot> tokens in the sequence.
        """
        B, T = input_ids.shape
        device = input_ids.device
        embeds = self.wte(input_ids).clone()

        latent_vectors = []
        for bot_pos in sorted(latent_positions):
            prefix = embeds[:, : bot_pos + 1]
            h = self._encode_block(prefix)
            h_t = h[:, -1, :]
            latent_vectors.append(h_t)
            # Next position after <bot> gets h_t (typically placeholder before <eot>)
            if bot_pos + 1 < T:
                embeds[:, bot_pos + 1] = h_t

        hidden = self._encode_block(embeds, use_checkpoint=True)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
        latent_out = torch.stack(latent_vectors, dim=1) if latent_vectors else torch.zeros(B, 0, self.n_embd, device=device)
        return logits, loss, latent_out

    def encode_state(self, state_ids: torch.Tensor) -> torch.Tensor:
        """Return final hidden state for a proof-state prefix."""
        if state_ids.dim() == 1:
            state_ids = state_ids.unsqueeze(0)
        embeds = self.wte(state_ids)
        hidden = self._encode_block(embeds)
        return hidden[:, -1, :]

    @torch.no_grad()
    def greedy_decode_from_hidden(
        self,
        h: torch.Tensor,
        max_len: int = 64,
        bos_id: int = 5,
    ) -> List[int]:
        """Decode tactic tokens starting from hidden state h."""
        device = h.device
        generated = []
        # h must be [1, 1, n_embd] — NOT [1, n_embd] (that breaks seq dim)
        if h.dim() == 1:
            cur_embed = h.unsqueeze(0).unsqueeze(0)
        elif h.dim() == 2:
            cur_embed = h.unsqueeze(1)
        else:
            cur_embed = h[:, -1:, :] if h.dim() == 3 else h.unsqueeze(0).unsqueeze(0)
        for _ in range(max_len):
            pos = self._pos_ids(cur_embed.size(1), device)
            x = self.drop(cur_embed + self.wpe(pos)[:, : cur_embed.size(1)])
            mask = nn.Transformer.generate_square_subsequent_mask(cur_embed.size(1), device=device)
            out = self.ln_f(self.transformer(x, mask=mask, is_causal=True))
            logits = self.lm_head(out[:, -1, :])
            next_id = logits.argmax(dim=-1).item()
            if next_id in (0, 2, 6):  # pad, eot, eos
                break
            generated.append(next_id)
            next_emb = self.wte(torch.tensor([[next_id]], device=device))
            cur_embed = torch.cat([cur_embed, next_emb], dim=1)
            if cur_embed.size(1) >= self.ctx_len - 1:
                break
        return generated

    @torch.no_grad()
    def sample_k_candidates_latent(
        self,
        state_ids: torch.Tensor,
        k: int = 8,
        sigma: float = 0.3,
        max_len: int = 64,
        tokenizer=None,
    ) -> List[str]:
        h = self.encode_state(state_ids)
        candidates = []
        seen = set()
        for i in range(k * 2):
            h_p = h + torch.randn_like(h) * sigma
            ids = self.greedy_decode_from_hidden(
                h_p.squeeze(0) if h_p.dim() > 1 else h_p, max_len=min(max_len, 24)
            )
            if tokenizer:
                text = tokenizer.decode(ids).strip()
            else:
                text = " ".join(map(str, ids))
            if text and text not in seen:
                seen.add(text)
                candidates.append(text)
            if len(candidates) >= k:
                break
        return candidates[:k]

    @torch.no_grad()
    def sample_k_candidates_cot(
        self,
        state_ids: torch.Tensor,
        k: int = 8,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_len: int = 64,
        tokenizer=None,
    ) -> List[str]:
        candidates = []
        seen = set()
        for _ in range(k * 3):
            ids = self._sample_sequence(state_ids, max_len, temperature, top_p)
            if tokenizer:
                text = tokenizer.decode(ids).strip()
            else:
                text = " ".join(map(str, ids))
            if text and text not in seen:
                seen.add(text)
                candidates.append(text)
            if len(candidates) >= k:
                break
        return candidates[:k]

    def _sample_sequence(
        self,
        prefix_ids: torch.Tensor,
        max_len: int,
        temperature: float,
        top_p: float,
    ) -> List[int]:
        device = prefix_ids.device
        if prefix_ids.dim() == 1:
            prefix_ids = prefix_ids.unsqueeze(0)
        generated = list(prefix_ids[0].tolist())
        for _ in range(max_len):
            inp = torch.tensor([generated[-self.ctx_len :]], device=device)
            logits, _ = self.forward_standard(inp)
            logits = logits[0, -1, :] / max(temperature, 1e-6)
            probs = F.softmax(logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=0)
            mask = cumsum <= top_p
            mask[0] = True
            filtered = sorted_idx[mask]
            if len(filtered) == 0:
                break
            p = probs[filtered] / probs[filtered].sum()
            next_id = filtered[torch.multinomial(p, 1)].item()
            if next_id in (0, 2, 6):
                break
            generated.append(next_id)
        return generated[len(prefix_ids[0]) :]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(vocab_size: int) -> CoconutTransformer:
    return CoconutTransformer(vocab_size=vocab_size)


def test_model():
    vocab_size = 256
    model = CoconutTransformer(vocab_size=vocab_size, n_layer=2, n_head=2, n_embd=64, ctx_len=128)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    B, T = 2, 32
    input_ids = torch.randint(7, vocab_size, (B, T), device=device)
    labels = input_ids.clone()
    labels[:, :8] = -100

    logits, loss = model.forward_standard(input_ids, labels)
    print(f"standard loss: {loss.item():.4f}, logits: {logits.shape}")

    input_ids[0, 10] = BOT_ID
    input_ids[0, 11] = EOT_ID
    logits, loss, latent = model.forward_coconut(input_ids, latent_positions=[10], labels=labels)
    print(f"coconut loss: {loss.item():.4f}, latent: {latent.shape}")

    loss.backward()
    print(f"params: {model.count_parameters():,}")
    if torch.cuda.is_available():
        print(f"GPU mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("Model tests OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        test_model()
