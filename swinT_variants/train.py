from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from datasets import build_dataloaders
from swin_base import create_model as create_swin_base
from swin_small import create_model as create_swin_small
from swin_tiny import create_model as create_swin_tiny


def build_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    model_key = model_name.lower()
    model_builders: dict[str, Callable[[int, bool], nn.Module]] = {
        "swin_tiny": create_swin_tiny,
        "swin_small": create_swin_small,
        "swin_base": create_swin_base,
    }
    if model_key not in model_builders:
        raise ValueError("model_name must be one of: swin_tiny, swin_small, swin_base")
    return model_builders[model_key](num_classes=num_classes, pretrained=pretrained)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        running_correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, running_correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        running_correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, running_correct / total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Swin Transformer variants on FGVC datasets")
    parser.add_argument("--model", type=str, default="swin_tiny", choices=["swin_tiny", "swin_small", "swin_base"])
    parser.add_argument("--dataset", type=str, default="cub", choices=["cub", "cars", "aircraft"])
    parser.add_argument("--data-root", type=str, required=True, help="Dataset root path")
    parser.add_argument("--output-dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--download", action="store_true", help="Download torchvision datasets when supported")
    parser.add_argument("--pretrained", action="store_true", help="Use timm pretrained ImageNet weights")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_dataloaders(
        dataset_name=args.dataset,
        data_root=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
    )
    model = build_model(model_name=args.model, num_classes=bundle.num_classes, pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc = 0.0
    best_ckpt = output_dir / f"{args.model}_{args.dataset}_best.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=bundle.train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_acc = evaluate(model=model, loader=bundle.val_loader, criterion=criterion, device=device)
        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "args": vars(args), "best_acc": best_acc}, best_ckpt)
            print(f"Saved best checkpoint to: {best_ckpt}")

    print(f"Training finished. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()
