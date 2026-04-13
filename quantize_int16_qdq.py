import argparse  # 命令行参数解析
import random  # 随机库，打乱校准图片顺序
from pathlib import Path  # 处理文件路径
from typing import List

import numpy as np
from PIL import Image  # 读取缩放文件

import onnx  # 加载和检查0NNX模型
from onnxruntime.quantization import (  # 导入量化相关工具
    CalibrationDataReader,  # 校准数据读取器的基类
    CalibrationMethod,  # 指定校准方法（Percentile）
    QuantFormat,  # 指定量化格式（QDQ）
    QuantType,  # 指定量化类型（QInt8\QInt16）
    quant_pre_process,  # 量化前预处理
    quantize_static,  # 执行静态量化
)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# 图像加载函数
# 输入图片路径、目标尺寸、归一化均值、标准差；输出模型输入格式的NumPy数组
def load_image(path: Path, input_size: int, mean: float, std: float) -> np.ndarray:
    img = Image.open(path).convert("L")  # 打开图片并转为“L”模式（单通道灰度图）
    img = img.resize((input_size, input_size))  # 图片缩放为固定大小
    arr = np.asarray(img, dtype=np.float32) / 255.0  # 图片转为float32的Numpy数组（0~255映射到0~1）
    arr = (arr - mean) / std  # 做标准化
    arr = arr[None, None, :, :]  # NCHW with batch=1
    return arr.astype(np.float32)

# 收集校准图片
# 从目录里递归收集图片
def collect_images(data_dir: Path, max_samples: int, seed: int) -> List[Path]:
    # 遍历目录下所有文件，只保留支持文件格式，得到所有图片路径列表
    files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if len(files) == 0:
        raise RuntimeError(f"在 {data_dir} 下未找到图像文件")
    # 创建带固定随机种子的随机数生成器，同样的seed会得到同样图片顺序
    rng = random.Random(seed)
    # 随机打乱
    rng.shuffle(files)
    return files[:max_samples]

# 校准数据读取器类（继承基类）
class ImageCalibrationDataReader(CalibrationDataReader):
    # 构造函数，传入图片路径列表、模型输入名、输入尺寸、均值和标准差
    def __init__(self, image_paths: List[Path], input_name: str, input_size: int, mean: float, std: float):
        # 图片预处理为模型输入格式，并存成一个列表，列表内每个元素是个字典
        self.items = [
            {input_name: load_image(p, input_size=input_size, mean=mean, std=std)}
            for p in image_paths
        ]
        # 创建迭代器，后面从这里依次取数据
        self._iter = iter(self.items)
    # 每次调用时返回一条校准数据
    def get_next(self):
        return next(self._iter, None)
    # 重置迭代器，允许重新从头遍历校准数据
    def rewind(self):
        self._iter = iter(self.items)

# 解析量化类型
def resolve_quant_type(name: str):
    # 尝试兼容不同 onnxruntime 版本，定义候选映射
    candidates = {
        "qint16": ["QInt16", "QINT16"],
        "quint16": ["QUInt16", "QUINT16"],
        "qint8": ["QInt8", "QINT8"],
        "quint8": ["QUInt8", "QUINT8"],
    }
    lowered = name.lower()  # 输入字符串统一转小写
    if lowered not in candidates:
        raise ValueError(f"不支持的量化类型: {name}")

    for attr in candidates[lowered]:  # 检查当前QuantType是否包含候选属性
        if hasattr(QuantType, attr):
            return getattr(QuantType, attr)

    raise RuntimeError(
        f"当前 onnxruntime.quantization.QuantType 中没有 {name}。\n"
        f"这通常表示你本地 onnxruntime 版本不支持该类型。"
    )


def main():
    parser = argparse.ArgumentParser()  # 创建命令行参数解析器
    # 输入原始ONNX模型路径
    parser.add_argument("--model", type=str, required=True, help="FP32 ONNX 模型")
    # 校准图片所在目录
    parser.add_argument("--calib-dir", type=str, required=True, help="校准样本目录")
    # 量化后模型输出路径
    parser.add_argument("--output", type=str, required=True, help="输出 INT16 QDQ ONNX")
    # 图片缩放尺寸，默认128
    parser.add_argument("--input-size", type=int, default=128)
    # 归一化均值，默认0.5
    parser.add_argument("--mean", type=float, default=0.5)
    # 归一化标准差，默认0.5
    parser.add_argument("--std", type=float, default=0.5)
    # 最少使用多少张图片做校准，默认20
    parser.add_argument("--max-samples", type=int, default=20)
    # 随机种子，默认42
    parser.add_argument("--seed", type=int, default=42)
    # 激活值量化类型，默认qint16
    parser.add_argument("--activation-type", type=str, default="qint16")
    # 权重量化类型，默认qint16
    parser.add_argument("--weight-type", type=str, default="qint16")
    # percentile校准用到的百分位参数，默认99.99
    parser.add_argument("--percentile", type=float, default=99.99)
    # 解析命令行参数
    args = parser.parse_args()

    # 字符串转path
    model_path = Path(args.model)
    calib_dir = Path(args.calib_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 生成预处理后中间模型路径
    preprocessed_path = out_path.with_name(out_path.stem + "_preprocessed.onnx")

    # 调用quant_pre_process对原始ONNX模型做量化前预处理，并输出到中间文件
    # 通常包括图优化、shape inference等
    print("[1/4] preprocessing ONNX ...")
    quant_pre_process(
        input_model_path=str(model_path),
        output_model_path=str(preprocessed_path),
    )

    # 读取模型输入信息
    print("[2/4] reading model input ...")
    model = onnx.load(str(preprocessed_path))
    if len(model.graph.input) == 0:
        raise RuntimeError("ONNX 模型没有输入")
    input_name = model.graph.input[0].name
    print(f"input_name = {input_name}")

    # 收集校准样本
    print("[3/4] collecting calibration samples ...")
    image_paths = collect_images(calib_dir, max_samples=args.max_samples, seed=args.seed)
    print(f"calibration samples = {len(image_paths)}")

    # 构造校准读取器
    reader = ImageCalibrationDataReader(
        image_paths=image_paths,
        input_name=input_name,
        input_size=args.input_size,
        mean=args.mean,
        std=args.std,
    )

    # 解析量化类型
    activation_type = resolve_quant_type(args.activation_type)
    weight_type = resolve_quant_type(args.weight_type)

    # 额外量化选项
    extra_options = {
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "CalibPercentile": args.percentile,
    }

    # 执行静态量化
    print("[4/4] quantizing ...")
    quantize_static(
        model_input=str(preprocessed_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,  # 在图中插入QL.DQL节点，而不直接替换成整形算子
        # quant_format=QuantFormat.QOperator,  # 在图中插入QL.DQL节点，而不直接替换成整形算子
        activation_type=activation_type,
        weight_type=weight_type,
        calibrate_method=CalibrationMethod.Percentile,
        extra_options=extra_options,
    )

    # 打印输出路径
    print(f"[OK] quantized model saved to: {out_path}")


if __name__ == "__main__":
    main()
