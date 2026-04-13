import argparse
import random
from pathlib import Path
from typing import List

import numpy as np
import onnx
from PIL import Image
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_image(path: Path, input_size: int, mean: float, std: float) -> np.ndarray:
    img = Image.open(path).convert("L")
    img = img.resize((input_size, input_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - mean) / std
    arr = arr[None, None, :, :]
    return arr.astype(np.float32)


def collect_images(data_dir: Path, max_samples: int, seed: int) -> List[Path]:
    files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not files:
        raise RuntimeError(f"在 {data_dir} 下未找到图像文件")
    rng = random.Random(seed)
    rng.shuffle(files)
    return files[:max_samples]


class ImageCalibrationDataReader(CalibrationDataReader):
    def __init__(self, image_paths: List[Path], input_name: str, input_size: int, mean: float, std: float):
        self.data = [
            {input_name: load_image(p, input_size=input_size, mean=mean, std=std)}
            for p in image_paths
        ]
        self._iter = iter(self.data)

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter(self.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="FP32 ONNX 模型路径")
    parser.add_argument("--calib-dir", type=str, required=True, help="校准图像目录")
    parser.add_argument("--output", type=str, required=True, help="输出 INT8 ONNX 路径")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--mean", type=float, default=0.5)
    parser.add_argument("--std", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--activation-type", type=str, default="qint8", choices=["qint8", "quint8"])
    parser.add_argument("--weight-type", type=str, default="qint8", choices=["qint8", "quint8"])
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--reduce-range", action="store_true")
    parser.add_argument("--per-channel", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)
    out_path = Path(args.output)
    calib_dir = Path(args.calib_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preprocessed_path = out_path.with_name(out_path.stem + "_preprocessed.onnx")

    print("[1/4] Preprocess ONNX")
    quant_pre_process(
        input_model_path=str(model_path),
        output_model_path=str(preprocessed_path),
    )

    print("[2/4] Read input name")
    model = onnx.load(str(preprocessed_path))
    if len(model.graph.input) == 0:
        raise RuntimeError("ONNX 模型没有输入")
    input_name = model.graph.input[0].name
    print("input_name =", input_name)

    print("[3/4] Collect calibration images")
    image_paths = collect_images(calib_dir, max_samples=args.max_samples, seed=args.seed)
    print("num calibration samples =", len(image_paths))

    reader = ImageCalibrationDataReader(
        image_paths=image_paths,
        input_name=input_name,
        input_size=args.input_size,
        mean=args.mean,
        std=args.std,
    )

    activation_type = QuantType.QInt8 if args.activation_type == "qint8" else QuantType.QUInt8
    weight_type = QuantType.QInt8 if args.weight_type == "qint8" else QuantType.QUInt8

    print("[4/4] Quantize")
    quantize_static(
        model_input=str(preprocessed_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=activation_type,
        weight_type=weight_type,
        calibrate_method=CalibrationMethod.Percentile,
        per_channel=args.per_channel,
        reduce_range=args.reduce_range,
        extra_options={
            "ActivationSymmetric": args.activation_type == "qint8",
            "WeightSymmetric": args.weight_type == "qint8",
            "CalibPercentile": args.percentile,
        },
    )

    print(f"[OK] INT8 quantized model saved to: {out_path}")


if __name__ == "__main__":
    main()
