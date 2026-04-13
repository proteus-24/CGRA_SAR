from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import torch

from smart_sar_atr.data import IMAGE_EXTENSIONS, load_sar_image_as_tensor
from smart_sar_atr.model import SMARTSARATR
from smart_sar_atr.utils import configure_torch_threads, load_checkpoint, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run inference with the SMART reconstruction.')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to a trained checkpoint.')
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to a single image or a directory to scan recursively.',
    )
    parser.add_argument('--output-csv', type=str, default=None, help='Optional CSV file for batch predictions.')
    parser.add_argument('--topk', type=int, default=3, help='How many classes to print per image.')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--mean', type=float, default=0.5)
    parser.add_argument('--std', type=float, default=0.5)
    return parser.parse_args()


def iter_inputs(input_path: Path) -> Iterable[Path]:
    if input_path.is_file():
        yield input_path
        return
    if not input_path.exists():
        raise FileNotFoundError(f'Input path does not exist: {input_path}')
    for path in sorted(input_path.rglob('*')):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def load_model(checkpoint_path: str, device: torch.device) -> Tuple[SMARTSARATR, Sequence[str]]:
    checkpoint = load_checkpoint(checkpoint_path, map_location='cpu')
    model = SMARTSARATR.from_checkpoint_config(checkpoint)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    class_names = checkpoint.get('class_names')
    if not class_names:
        raise KeyError('Checkpoint does not contain `class_names`.')
    return model, class_names


@torch.inference_mode()
def predict_one(
    model: SMARTSARATR,
    image_path: Path,
    class_names: Sequence[str],
    device: torch.device,
    mean: float,
    std: float,
) -> List[Tuple[str, float]]:
    image_size = model.config.input_size
    tensor = load_sar_image_as_tensor(
        image_path,
        image_size=image_size,
        mean=mean,
        std=std,
        augment=False,
    )
    tensor = tensor.unsqueeze(0).to(device)
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
    values, indices = torch.sort(probabilities, descending=True)
    return [(class_names[int(idx)], float(val)) for val, idx in zip(values, indices)]


def main() -> None:
    args = parse_args()
    configure_torch_threads(1)
    device = resolve_device(args.device)

    model, class_names = load_model(args.checkpoint, device)

    rows = []
    for image_path in iter_inputs(Path(args.input)):
        ranked = predict_one(
            model=model,
            image_path=image_path,
            class_names=class_names,
            device=device,
            mean=args.mean,
            std=args.std,
        )
        topk = ranked[: args.topk]
        print(f'\n{image_path}')
        for class_name, score in topk:
            print(f'  {class_name:<20s} {score:.4f}')

        row = {'path': str(image_path)}
        row['pred_class'] = topk[0][0]
        row['pred_score'] = topk[0][1]
        for i, (class_name, score) in enumerate(topk, start=1):
            row[f'top{i}_class'] = class_name
            row[f'top{i}_score'] = score
        rows.append(row)

    if args.output_csv and rows:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with output_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f'\nSaved predictions to: {output_path}')


if __name__ == '__main__':
    main()
