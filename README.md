# CGRA-SAR

基于 PyTorch 复现论文 *SMART: High-Performance SAR ATR through Model-Architecture Co-Design on FPGA* 的模型部分，用于合成孔径雷达（SAR）灰度图像分类。仓库包含训练、推理、ONNX 导出和量化分析代码。硬件部分提供算子分析工具，未包含完整的 CGRA 或 FPGA 实现。

> **模型版本**　当前 [model.py](smart_sar_atr/model.py) 使用 4×4 主干卷积核。[model_pre.py](smart_sar_atr/model_pre.py) 保留原论文的 5×5 版本。比较结果时请注明模型版本。

## 快速开始

在仓库根目录使用独立的 Python 环境。根据 CPU 或 CUDA 环境[安装 PyTorch](https://pytorch.org/get-started/locally/)，再安装基础依赖并检查命令行入口。

```sh
python -m pip install "numpy>=1.24" "Pillow>=10.0"
python train.py --help
python infer.py --help
```

导出和验证 ONNX 模型还需安装以下依赖。

```sh
python -m pip install "onnx>=1.16" "onnxscript>=0.1" onnxruntime
```

## 仓库导航

| 任务 | 文件 |
| --- | --- |
| 数据加载 | [data.py](smart_sar_atr/data.py) |
| 训练与推理 | [train.py](train.py) · [infer.py](infer.py) |
| FP32 导出 | [export_onnx_fp32.py](export_onnx_fp32.py) |
| QDQ 量化 | [INT8](quantize_int8_qdq.py) · [INT16](quantize_int16_qdq.py) |
| ONNX 精度验证 | [validate_onnx_reuse_loader.py](validate_onnx_reuse_loader.py) |
| 硬件算子报告 | [ONNX 解析脚本](quantize/parse_onnx_for_hw_simplified.py) |
| 已保存的模型与日志 | [runs](runs/) |

## 模型结构

1. **5 个浅层 CNN Block**
   - `Conv2d(5x5)`/`Conv2d(4x4)`
   - `BatchNorm2d`
   - `MaxPool2d(3x3, stride=2, padding=1)`
2. **Spatial Self-Attention**
3. **Channel Self-Attention**
4. **Cross Attention**
   - `Q` 来自 channel attention 输出的 reshape
   - `K,V` 来自 spatial attention 输出
5. **Output Projection**
   - `Conv2d(final_spatial x final_spatial)`
   - `BatchNorm2d`
   - `ReLU`
   - `Linear -> 分类`

## 实现细节

### 默认配置

- 输入默认是 **128 x 128 单通道灰度图**。
- backbone 使用 **5 个 CNN block**。
- attention 使用 **3 个 head**。
- 默认使用论文中的 **softmax-free attention**：
  - 对 `Q/K` 先做 `ReLU`
  - 再做 `L1` 保幅的 power normalization
  - 默认 `p = 2`
- 输出投影卷积默认输出 **48 个通道**。

### 论文未给出、这里做了合理补全的部分

论文没有把训练细节和部分层级实现完全写透，所以这里做了工程化补全：

- attention 中加入了 **output projection + residual + layer norm**
  - 这是根据论文硬件部分提到的 `Linear and Residual` 与 `LayerNorm` 推断补齐的。
- backbone 的前 5 个 block **默认不加 ReLU**
  - 因为论文 Fig.2 的 CNN block 图里没有显式画出 ReLU。
  - 如果想做对照实验，可以用 `--backbone-relu` 打开。
- 训练超参数（学习率、epoch、优化器等）论文未明确给出，因此脚本里采用了**合理默认值**，并支持命令行改动。

## 数据集

代码采用类似 `ImageFolder` 的目录结构：

```text
data_conv/
  train/
    class_0/
      xxx.png
      yyy.png
    class_1/
      zzz.png
  val/
    class_0/
    class_1/
  test/
    class_0/
    class_1/
```

支持的文件格式：

- 图像：`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`
- NumPy：`.npy`

示例使用 MSTAR SOC 的 10 个类别，覆盖 15° 和 17° 两个仰角。[原始数据](data/) 为 ASCII 格式，[转换后的数据](data_conv/) 为 PNG 格式。数据来源见 [AConvNet-FUSAR](https://github.com/gordonjun2/AConvNet-FUSAR)。

省略 `--val-dir` 时，训练脚本从训练集按类别分层抽样生成验证集。

## 训练

```sh
python train.py --train-dir data_conv/train --test-dir data_conv/test --output-dir runs/example --val-split 0.1
```

以下文件保存在 `runs/example/` 中。

- `best.pt`：最佳 checkpoint
- `last.pt`：最后一个 epoch 的 checkpoint
- `metrics.csv`：逐 epoch 日志
- `run_config.json`：训练配置
- `test_metrics.json`：测试集评估（如果提供测试集）

## 推理与导出

使用上一步生成的检查点。单张推理时，将 `--input` 指向图像文件。

```sh
python infer.py --checkpoint runs/example/best.pt --input data_conv/test --output-csv runs/example/preds.csv
python export_onnx_fp32.py --checkpoint runs/example/best.pt --output runs/example/smart_fp32.onnx
```
