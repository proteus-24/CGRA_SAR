from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

from smart_sar_atr.data import create_dataloaders
from smart_sar_atr.engine import append_metrics_row, evaluate, save_checkpoint, save_json, train_one_epoch
from smart_sar_atr.model import SMARTConfig, SMARTSARATR, count_parameters
from smart_sar_atr.utils import configure_torch_threads, resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train the reconstructed SMART SAR ATR model.'
    )
    parser.add_argument('--train-dir', type=str, required=True, help='Path to train split.')
    parser.add_argument('--val-dir', type=str, default=None, help='Path to val split.')
    parser.add_argument('--test-dir', type=str, default=None, help='Path to test split.')
    parser.add_argument('--output-dir', type=str, default='runs/smart', help='Output directory.')
    parser.add_argument('--input-size', type=int, default=128, help='Input image size.')
    parser.add_argument('--num-classes', type=int, default=None, help='Override the class count.')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--val-split', type=float, default=0.1)
    parser.add_argument('--mean', type=float, default=0.5)
    parser.add_argument('--std', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--amp', action='store_true', help='Enable AMP on CUDA.')
    parser.add_argument('--resume', type=str, default=None, help='Resume from a checkpoint.')
    parser.add_argument(
        '--standard-softmax',
        action='store_true',
        help='Use standard softmax attention instead of the paper\'s softmax-free attention.',
    )
    parser.add_argument(
        '--backbone-relu',
        action='store_true',
        help='Enable ReLU inside the five backbone CNN blocks.',
    )
    parser.add_argument('--attention-hidden-dim', type=int, default=48)
    parser.add_argument('--attention-heads', type=int, default=3)
    parser.add_argument('--attention-power', type=float, default=2.0)
    parser.add_argument('--output-channels', type=int, default=48)
    return parser.parse_args()


def build_model_config(args: argparse.Namespace, num_classes: int) -> SMARTConfig:
    return SMARTConfig(
        num_classes=num_classes,
        input_channels=1,
        input_size=args.input_size,
        backbone_channels=64,
        num_backbone_blocks=5,
        attention_hidden_dim=args.attention_hidden_dim,
        attention_heads=args.attention_heads,
        attention_power=args.attention_power,
        softmax_free=not args.standard_softmax,
        backbone_use_relu=args.backbone_relu,
        output_channels=args.output_channels,
    )


def main() -> None:
    args = parse_args()
    configure_torch_threads(1)
    set_seed(args.seed)
    device = resolve_device(args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = create_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        image_size=args.input_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mean=args.mean,
        std=args.std,
        val_split=args.val_split,
        seed=args.seed,
    )

    num_classes = args.num_classes or len(data.class_names)
    if num_classes != len(data.class_names):
        raise ValueError(
            f'num_classes={num_classes} does not match the discovered classes '
            f'({len(data.class_names)}: {data.class_names}).'
        )

    model_config = build_model_config(args, num_classes=num_classes)
    model = SMARTSARATR(model_config).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')

    start_epoch = 0
    best_val_acc = float('-inf')
    best_state_dict = copy.deepcopy(model.state_dict())

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        start_epoch = int(checkpoint.get('epoch', -1)) + 1
        best_val_acc = float(checkpoint.get('best_val_acc', float('-inf')))
        best_state_dict = copy.deepcopy(model.state_dict())
        print(f'Resumed from {args.resume} at epoch {start_epoch}.')

    metadata = {
        'args': vars(args),
        'class_names': data.class_names,
        'dataset_sizes': {
            'train': data.train_size,
            'val': data.val_size,
            'test': data.test_size,
        },
        'model_config': model_config.to_dict(),
        'parameter_count': count_parameters(model),
    }
    save_json(output_dir / 'run_config.json', metadata)

    print('Training SMART reconstruction with configuration:')
    print(json.dumps(metadata, indent=2, ensure_ascii=False))

    if data.train is None:
        raise ValueError('A training split is required for train.py.')

    log_csv = output_dir / 'metrics.csv'
    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_one_epoch(
            model=model,
            loader=data.train,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp=args.amp,
            grad_clip=args.grad_clip,
        )
        scheduler.step()

        row: Dict[str, float | int] = {
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_acc1': train_metrics['acc1'],
            'lr': optimizer.param_groups[0]['lr'],
        }

        if data.val is not None:
            val_metrics = evaluate(
                model=model,
                loader=data.val,
                criterion=criterion,
                device=device,
                amp=args.amp,
            )
            row['val_loss'] = val_metrics['loss']
            row['val_acc1'] = val_metrics['acc1']
            metric_for_best = float(val_metrics['acc1'])
        else:
            metric_for_best = float(train_metrics['acc1'])

        append_metrics_row(log_csv, row)

        if metric_for_best > best_val_acc:
            best_val_acc = metric_for_best
            best_state_dict = copy.deepcopy(model.state_dict())
            save_checkpoint(
                output_dir / 'best.pt',
                {
                    'epoch': epoch,
                    'model_state': best_state_dict,
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'best_val_acc': best_val_acc,
                    'class_names': data.class_names,
                    'model_config': model_config.to_dict(),
                    'args': vars(args),
                },
            )

        save_checkpoint(
            output_dir / 'last.pt',
            {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'class_names': data.class_names,
                'model_config': model_config.to_dict(),
                'args': vars(args),
            },
        )

        summary = (
            f"Epoch {epoch + 1:03d}/{args.epochs:03d} | "
            f"train_loss={row['train_loss']:.4f} train_acc1={row['train_acc1']:.2f}%"
        )
        if 'val_acc1' in row:
            summary += f" | val_loss={row['val_loss']:.4f} val_acc1={row['val_acc1']:.2f}%"
        summary += f" | best_acc1={best_val_acc:.2f}%"
        print(summary)

    model.load_state_dict(best_state_dict)

    if data.test is not None:
        test_metrics = evaluate(
            model=model,
            loader=data.test,
            criterion=criterion,
            device=device,
            amp=args.amp,
        )
        save_json(output_dir / 'test_metrics.json', test_metrics)
        print(
            f"Test results | loss={test_metrics['loss']:.4f} "
            f"acc1={test_metrics['acc1']:.2f}%"
        )

    print(f'Finished. Best checkpoint saved to: {output_dir / "best.pt"}')


if __name__ == '__main__':
    main()
