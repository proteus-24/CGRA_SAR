import argparse
from pathlib import Path

import torch

from smart_sar_atr.model import SMARTSARATR


def build_model_from_checkpoint(ckpt: dict, device: torch.device):
    model = SMARTSARATR.from_checkpoint_config(ckpt)

    state_dict = (
        ckpt.get("model_state", None)
        or ckpt.get("model_state_dict", None)
        or ckpt.get("state_dict", None)
    )
    if state_dict is None:
        raise KeyError("checkpoint 中未找到 model_state / model_state_dict / state_dict")

    missing, unexpected = model.load_state_dict(state_dict, strict=True)

    if missing:
        print("[WARN] load_state_dict 缺失参数：")
        for k in missing:
            print("  -", k)

    if unexpected:
        print("[WARN] load_state_dict 多余参数：")
        for k in unexpected:
            print("  -", k)

    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    print("[INFO] checkpoint keys:", ckpt.keys())

    model = build_model_from_checkpoint(ckpt, device)

    dummy = torch.randn(args.batch_size, 1, args.input_size, args.input_size, device=device)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },
    )

    print(f"[OK] ONNX exported to: {out_path}")


if __name__ == "__main__":
    main()
