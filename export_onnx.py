from __future__ import annotations

import argparse
from pathlib import Path

import torch

from smart_sar_atr.model import SMARTSARATR
from smart_sar_atr.utils import configure_torch_threads, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export SMART checkpoint to ONNX.')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--opset', type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_torch_threads(1)
    checkpoint = load_checkpoint(args.checkpoint, map_location='cpu')
    model = SMARTSARATR.from_checkpoint_config(checkpoint)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    dummy = torch.randn(1, model.config.input_channels, model.config.input_size, model.config.input_size)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        torch.onnx.export(
            model,
            dummy,
            output_path,
            opset_version=args.opset,
            input_names=['input'],
            output_names=['logits'],
            dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            'ONNX export requires the `onnx` and `onnxscript` packages. '
            'Please run `pip install onnx onnxscript` and try again.'
        ) from exc

    print(f'Exported ONNX model to: {output_path}')


if __name__ == '__main__':
    main()
