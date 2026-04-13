# SMART 论文模型复现（PyTorch）

这是对论文 **SMART: High-Performance SAR ATR through Model-Architecture Co-Design on FPGA** 的**模型侧**复现代码，包含：

- `train.py`：训练脚本
- `infer.py`：单张 / 文件夹推理脚本
- `export_onnx.py`：导出 ONNX，便于后续硬件部署
- `smart_sar_atr/model.py`：SMART 模型实现
- `smart_sar_atr/data.py`：通用 SAR 灰度图分类数据加载器
- `quantize_in16_qdq.py`：对SMART模型进行INT16 QDQ量化
- `validate_onnx.py`：对`.onnx`作精度验证
- `runs`：运行结果文件夹，包括不同精度下的`.onnx`文件
- `quantize/parse_onnx_for_hw_simplified`：`.onnx`解析脚本，自动形成`.md`的硬件算子报告，便于手工部署/编译

注意：为适配本工作中的硬件规模，`model.py`中将backbone的卷积核修改为 4x4，而`model_pre.py`为原论文中所采用的 5x5 卷积核

版本需求：
- numpy>=1.24
- Pillow>=10.0
- onnx>=1.16
- onnxscript>=0.1


## 1. 复现范围

本复现聚焦于论文里的 **CNN + spatial/channel/cross attention** 模型

对应论文中的结构：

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

## 2. 和论文对齐的关键实现点

### 已严格按论文落实的部分

- 输入默认是 **128 x 128 单通道灰度图**。
- backbone 使用 **5 个 CNN block**。
- attention 使用 **3 个 head**。
- 默认使用论文中的 **softmax-free attention**：
  - 对 `Q/K` 先做 `ReLU`
  - 再做 `L1` 保幅的 power normalization
  - 默认 `p = 2`
- 输出投影卷积默认输出 **48 个通道**，这样整个模型参数量约为 **489,514（约 0.49M）**，与论文表中的规模基本对齐。

### 论文未给出、这里做了合理补全的部分

论文没有把训练细节和部分层级实现完全写透，所以这里做了工程化补全：

- attention 中加入了 **output projection + residual + layer norm**
  - 这是根据论文硬件部分提到的 `Linear and Residual` 与 `LayerNorm` 推断补齐的。
- backbone 的前 5 个 block **默认不加 ReLU**
  - 因为论文 Fig.2 的 CNN block 图里没有显式画出 ReLU。
  - 如果想做对照实验，可以用 `--backbone-relu` 打开。
- 训练超参数（学习率、epoch、优化器等）论文未明确给出，因此脚本里采用了**合理默认值**，并支持命令行改动。

## 3. 数据组织方式

代码采用类似 `ImageFolder` 的目录结构：

```text
data/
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

默认采用了MSTAR SOC数据集，10 class，包含15°和17° 2个仰角的SAR图像

来源：https://github.com/gordonjun2/AConvNet-FUSAR?tab=readme-ov-file

原始数据为`ASCII`格式（/data），通过脚本修改为`.png`格式（/data_conv）

不提供 `--val-dir`，训练脚本自动从 `train` 中按类别分层抽样出验证集。

## 4. 安装

先按机器环境安装 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
```

## 5. 训练

```bash
python train.py `
  --train-dir "/path/to/train_folder" `
  --test-dir "/path/to/test_folder" `
  --output-dir runs/smart_mstar `
  --val-split 0.1
```

训练产物：

- `best.pt`：最佳 checkpoint
- `last.pt`：最后一个 epoch 的 checkpoint
- `metrics.csv`：逐 epoch 日志
- `run_config.json`：训练配置
- `test_metrics.json`：测试集评估（如果提供测试集）

## 6. 推理

### 单张图

```bash
python infer.py `
  --checkpoint runs/smart_mstar/best.pt `
  --input /path/to/example.png
```

### 整个文件夹

```bash
python infer.py `
  --checkpoint runs/smart_mstar/best.pt `
  --input /path/to/test_folder `
  --output-csv runs/smart_mstar/preds.csv
```

## 7. 导出 ONNX

```bash
python export_onnx_fp32.py `
  --checkpoint runs\smart_mstar\best.pt `
  --output runs\smart_mstar\smart_fp32.onnx
```