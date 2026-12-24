"""Training loop for the baseline SignConvGRU model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from signbridge.models.baseline import SignConvGRU
from signbridge.models.dataset import SignBridgeDataset


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.train()
    scaler = GradScaler("cuda", enabled=use_amp)
    total_loss = 0.0
    correct = 0
    total = 0

    for x, mask, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=use_amp):
            logits = model(x, mask)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = y.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, mask, y in tqdm(loader, desc="Val", leave=False):
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with autocast("cuda", enabled=use_amp):
            logits = model(x, mask)
            loss = criterion(logits, y)

        batch_size = y.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += batch_size

    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline SignConvGRU on a fold.")
    parser.add_argument("--cache-root", type=Path, default=Path("data/cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--run-name", type=str, default="convgru_v2")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--time-mask-prob", type=float, default=0.5)
    parser.add_argument("--drop-empty-hands", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    index_df = pd.read_parquet(args.cache_root / "index.parquet")
    folds_df = pd.read_csv(args.cache_root / "folds.csv")
    df = index_df.merge(folds_df, on="sequence_id", how="inner")

    train_df = df[df["fold"] != args.fold].reset_index(drop=True)
    val_df = df[df["fold"] == args.fold].reset_index(drop=True)

    train_ds = SignBridgeDataset(
        train_df,
        args.cache_root,
        max_len=args.max_len,
        augment=True,
        drop_empty_hand_frames=args.drop_empty_hands,
        time_mask_prob=args.time_mask_prob,
        seed=args.seed,
    )
    val_ds = SignBridgeDataset(
        val_df,
        args.cache_root,
        max_len=args.max_len,
        augment=False,
        drop_empty_hand_frames=args.drop_empty_hands,
        time_mask_prob=0.0,
        seed=args.seed,
    )

    persistent = False
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=persistent,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=persistent,
    )

    model = SignConvGRU(
        in_features=570,
        hidden_dim=256,
        num_classes=250,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc = 0.0
    history: list[dict[str, float]] = []
    ckpt_path = args.out_dir / f"{args.run_name}_fold{args.fold}_best.pt"

    print(
        f"Run: {args.run_name} | Device: {device} | "
        f"Train: {len(train_ds)} | Val: {len(val_ds)}"
    )
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, use_amp
        )
        va_loss, va_acc = evaluate(model, val_loader, criterion, device, use_amp)
        scheduler.step()

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), ckpt_path)

    elapsed = time.perf_counter() - t0
    metrics_path = args.out_dir / f"{args.run_name}_fold{args.fold}_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "run_name": args.run_name,
                "fold": args.fold,
                "best_val_acc": best_acc,
                "elapsed_sec": elapsed,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done in {elapsed:.1f}s | Best val acc: {best_acc:.4f} | Saved: {ckpt_path}")


if __name__ == "__main__":
    main()