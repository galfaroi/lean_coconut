#!/usr/bin/env python3
"""Training loop with Coconut curriculum."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (
    BATCH_SIZE,
    DATA_DIR,
    EPOCHS_PER_STAGE,
    GRAD_ACCUM,
    LR,
    MODELS_DIR,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from .data import load_jsonl, prepare_dataset
from .dataset import ProofDataset, collate_fn
from .model import CoconutTransformer, build_model
from .tokenizer_utils import load_or_train_tokenizer


def cosine_lr(step: int, warmup: int, total: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def train_stage(
    model: CoconutTransformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stage: int,
    epochs: int,
    device: torch.device,
    log_path: Path,
    lr_scale: float = 1.0,
) -> float:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR * (0.5 ** stage) * lr_scale, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * epochs
    global_step = 0
    best_val = float("inf")

    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Stage {stage} Epoch {epoch+1}/{epochs}")

        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            bot_positions_list = batch["bot_positions"]

            if stage == 0:
                _, loss = model.forward_standard(input_ids, labels)
            else:
                # Use first sample's bot positions (same stage structure per batch)
                positions = bot_positions_list[0] if bot_positions_list else []
                _, loss, _ = model.forward_coconut(input_ids, latent_positions=positions, labels=labels)

            loss = loss / GRAD_ACCUM
            loss.backward()

            if (batch_idx + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                lr = cosine_lr(global_step, WARMUP_STEPS, total_steps, LR * (0.5 ** stage) * lr_scale)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            epoch_loss += loss.item() * GRAD_ACCUM
            n_batches += 1
            pbar.set_postfix(loss=f"{epoch_loss/n_batches:.4f}")

        val_loss = evaluate_loss(model, val_loader, stage, device)
        entry = {
            "stage": stage,
            "epoch": epoch,
            "train_loss": epoch_loss / max(n_batches, 1),
            "val_loss": val_loss,
            "time": time.time(),
        }
        with log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"Stage {stage} epoch {epoch}: train={entry['train_loss']:.4f} val={val_loss:.4f}")
        best_val = min(best_val, val_loss)

    return best_val


@torch.no_grad()
def evaluate_loss(model, loader, stage, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        if stage == 0:
            _, loss = model.forward_standard(input_ids, labels)
        else:
            positions = batch["bot_positions"][0]
            _, loss, _ = model.forward_coconut(input_ids, latent_positions=positions, labels=labels)
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


def save_checkpoint(model, path: Path, stage: int, val_loss: float, vocab_size: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "stage": stage,
            "val_loss": val_loss,
            "vocab_size": vocab_size,
        },
        path,
    )
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path: Path, device: torch.device) -> tuple:
    ckpt = torch.load(path, map_location=device)
    vocab_size = ckpt.get("vocab_size", 8192)
    model = build_model(vocab_size).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=None)
    parser.add_argument("--all-stages", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS_PER_STAGE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None, help="Debug: limit steps per epoch")
    parser.add_argument("--force-stage2", action="store_true",
                        help="Skip val-loss threshold check and always run Stage 2")
    parser.add_argument("--from-checkpoint", type=str, default=None,
                        help="Load this checkpoint before training (warm-start)")
    parser.add_argument("--lr-scale", type=float, default=1.0,
                        help="Multiply the stage LR by this factor (e.g. 0.5 for more conservative fine-tuning)")
    args = parser.parse_args()

    if args.prepare_data or not (DATA_DIR / "train.jsonl").exists():
        prepare_dataset()

    tokenizer = load_or_train_tokenizer()
    train_ex = load_jsonl(DATA_DIR / "train.jsonl")
    val_ex = load_jsonl(DATA_DIR / "val.jsonl")
    if not val_ex:
        val_ex = train_ex[: max(1, len(train_ex) // 10)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.from_checkpoint:
        ckpt_path = Path(args.from_checkpoint)
        print(f"Warm-starting from checkpoint: {ckpt_path}")
        model, _ = load_checkpoint(ckpt_path, device)
    else:
        model = build_model(tokenizer.vocab_size).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    log_path = MODELS_DIR / "training_log.jsonl"
    stages = [0, 1, 2] if args.all_stages else ([args.stage] if args.stage is not None else [0])
    val_losses = {}

    for stage in stages:
        min_len = 1 if stage == 0 else stage + 1
        train_ds = ProofDataset(train_ex, tokenizer, stage=stage, min_length=min_len)
        val_ds = ProofDataset(val_ex, tokenizer, stage=stage, min_length=min_len)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            drop_last=len(train_ds) > args.batch_size,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate_fn)

        val_loss = train_stage(model, train_loader, val_loader, stage, args.epochs, device, log_path, lr_scale=args.lr_scale)
        val_losses[stage] = val_loss
        save_checkpoint(model, MODELS_DIR / f"stage_{stage}.pt", stage, val_loss, tokenizer.vocab_size)

        if stage == 1 and args.all_stages and not args.force_stage2:
            if val_losses.get(1, 1e9) >= val_losses.get(0, 1e9):
                print("Skipping stage 2: stage 1 did not improve over stage 0")
                break

    print("Training complete.")


if __name__ == "__main__":
    main()
