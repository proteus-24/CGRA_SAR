from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.value = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.value = value
        self.sum += value * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def top1_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    correct = (predictions == targets).float().mean()
    return float(correct.item() * 100.0)


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    amp: bool = False,
    grad_clip: Optional[float] = None,
) -> Dict[str, float]:
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    autocast_enabled = amp and device.type == 'cuda'
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None and autocast_enabled:
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_size = targets.size(0)
        loss_meter.update(float(loss.item()), batch_size)
        acc_meter.update(top1_accuracy(logits.detach(), targets), batch_size)

    return {'loss': loss_meter.avg, 'acc1': acc_meter.avg}


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Iterable,
    criterion: Optional[nn.Module],
    device: torch.device,
    amp: bool = False,
) -> Dict[str, float]:
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    autocast_enabled = amp and device.type == 'cuda'
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=autocast_enabled):
            logits = model(images)
            loss = criterion(logits, targets) if criterion is not None else None

        batch_size = targets.size(0)
        if loss is not None:
            loss_meter.update(float(loss.item()), batch_size)
        acc_meter.update(top1_accuracy(logits, targets), batch_size)

    result = {'acc1': acc_meter.avg}
    if criterion is not None:
        result['loss'] = loss_meter.avg
    return result


def save_checkpoint(path: str | Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def append_metrics_row(csv_path: str | Path, row: Dict[str, float | int]) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_json(path: str | Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
