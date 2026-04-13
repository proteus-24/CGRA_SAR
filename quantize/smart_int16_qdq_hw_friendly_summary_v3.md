# ONNX 硬件视角逐层计算说明书

## 模型输入
- `input`: shape=[-1, 1, 128, 128], dtype=float32

## 模型输出
- `logits`: shape=[-1, 10], dtype=float32

## 层统计
- 关注层总数: `129`
- 核心计算层数: `30`
- 次级计算层数: `40`
- 辅助层数: `59`

## 模型计算摘要
- backbone 核心层数: `10`
- channel_attention 核心层数: `6`
- spatial_attention 核心层数: `6`
- cross_attention 核心层数: `6`
- head 核心层数: `2`
- 核心 MAC 类层数: `25`
- 核心 Pool 类层数: `5`
- 次级轻量逐元素层数: `25`
- 次级归约/归一化层数: `15`

## 核心计算层总览表
| 层号 | 模块 | 算子 | 计算类型 | 输入特征图 | 权重 | bias | 输出特征图 | MAC数 | 资源 |
|---|---|---|---|---|---|---|---|---:|---|
| 0 | backbone | Conv | MAC | [-1, 1, 128, 128] | [64, 1, 4, 4] | Y | [-1, 64, 128, 128] | 16777216 | MAC 阵列 / PE 阵列 |
| 1 | backbone | MaxPool | POOL | [-1, 64, 128, 128] | - | - | [-1, 64, 64, 64] | - | Pool / 比较单元 |
| 2 | backbone | Conv | MAC | [-1, 64, 64, 64] | [64, 64, 4, 4] | Y | [-1, 64, 64, 64] | 268435456 | MAC 阵列 / PE 阵列 |
| 3 | backbone | MaxPool | POOL | [-1, 64, 64, 64] | - | - | [-1, 64, 32, 32] | - | Pool / 比较单元 |
| 4 | backbone | Conv | MAC | [-1, 64, 32, 32] | [64, 64, 4, 4] | Y | [-1, 64, 32, 32] | 67108864 | MAC 阵列 / PE 阵列 |
| 5 | backbone | MaxPool | POOL | [-1, 64, 32, 32] | - | - | [-1, 64, 16, 16] | - | Pool / 比较单元 |
| 6 | backbone | Conv | MAC | [-1, 64, 16, 16] | [64, 64, 4, 4] | Y | [-1, 64, 16, 16] | 16777216 | MAC 阵列 / PE 阵列 |
| 7 | backbone | MaxPool | POOL | [-1, 64, 16, 16] | - | - | [-1, 64, 8, 8] | - | Pool / 比较单元 |
| 8 | backbone | Conv | MAC | [-1, 64, 8, 8] | [64, 64, 4, 4] | Y | [-1, 64, 8, 8] | 4194304 | MAC 阵列 / PE 阵列 |
| 9 | backbone | MaxPool | POOL | [-1, 64, 8, 8] | - | - | [-1, 64, 4, 4] | - | Pool / 比较单元 |
| 13 | channel_attention | MatMul | MAC | [-1, 64, 16] | [16, 48] | - | [-1, 64, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 14 | channel_attention | MatMul | MAC | [-1, 64, 16] | [16, 48] | - | [-1, 64, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 15 | channel_attention | MatMul | MAC | [-1, 64, 16] | [16, 48] | - | [-1, 64, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 21 | spatial_attention | MatMul | MAC | [-1, 16, 64] | [64, 48] | - | [-1, 16, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 22 | spatial_attention | MatMul | MAC | [-1, 16, 64] | [64, 48] | - | [-1, 16, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 23 | spatial_attention | MatMul | MAC | [-1, 16, 64] | [64, 48] | - | [-1, 16, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 69 | channel_attention | MatMul | MAC | [-1, 3, 64, 16] | - | - | [-1, 3, 64, 64] | 196608 | MAC 阵列 / PE 阵列 |
| 72 | spatial_attention | MatMul | MAC | [-1, 3, 16, 16] | - | - | [-1, 3, 16, 16] | 12288 | MAC 阵列 / PE 阵列 |
| 73 | channel_attention | MatMul | MAC | [-1, 3, 64, 64] | - | - | [-1, 3, 64, 16] | 196608 | MAC 阵列 / PE 阵列 |
| 76 | spatial_attention | MatMul | MAC | [-1, 3, 16, 16] | - | - | [-1, 3, 16, 16] | 12288 | MAC 阵列 / PE 阵列 |
| 79 | channel_attention | MatMul | MAC | [-1, 64, 48] | [48, 16] | - | [-1, 64, 16] | 49152 | MAC 阵列 / PE 阵列 |
| 82 | spatial_attention | MatMul | MAC | [-1, 16, 48] | [48, 64] | - | [-1, 16, 64] | 49152 | MAC 阵列 / PE 阵列 |
| 87 | cross_attention | MatMul | MAC | [-1, 16, 64] | [64, 48] | - | [-1, 16, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 88 | cross_attention | MatMul | MAC | [-1, 16, 64] | [64, 48] | - | [-1, 16, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 89 | cross_attention | MatMul | MAC | [-1, 16, 64] | [64, 48] | - | [-1, 16, 48] | 49152 | MAC 阵列 / PE 阵列 |
| 115 | cross_attention | MatMul | MAC | [-1, 3, 16, 16] | - | - | [-1, 3, 16, 16] | 12288 | MAC 阵列 / PE 阵列 |
| 117 | cross_attention | MatMul | MAC | [-1, 3, 16, 16] | - | - | [-1, 3, 16, 16] | 12288 | MAC 阵列 / PE 阵列 |
| 120 | cross_attention | MatMul | MAC | [-1, 16, 48] | [48, 64] | - | [-1, 16, 64] | 49152 | MAC 阵列 / PE 阵列 |
| 125 | head | Conv | MAC | [-1, 64, 4, 4] | [48, 64, 4, 4] | Y | [-1, 48, 1, 1] | 49152 | MAC 阵列 / PE 阵列 |
| 128 | head | Gemm | MAC | [-1, 48] | [10, 48] | Y | [-1, 10] | 480 | MAC 阵列 / PE 阵列 |

## 核心计算层
### [0] Conv — /backbone/backbone.0/conv/Conv
- 模块分组: `backbone`
- 计算类型: `MAC`
- 输入特征图: `[-1, 1, 128, 128]`
- 权重: `onnx::Conv_547_quantized`, shape=`[64, 1, 4, 4]`
- bias: `onnx::Conv_548_quantized`, shape=`[64]`
- 输出特征图: `[-1, 64, 128, 128]`
- 算子参数: `{'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1, 'kernel_shape': [4, 4], 'pads': [1, 1, 2, 2], 'strides': [1, 1]}`
- 量化:
- x: int16, s=3.050e-05, zp=0
- w: int16, s=2.818e-04, zp=0
- y: int16, s=3.257e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `16777216`
- 计算模板: 输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [1] MaxPool — /backbone/backbone.0/pool/MaxPool
- 模块分组: `backbone`
- 计算类型: `POOL`
- 输入特征图: `[-1, 64, 128, 128]`
- 输出特征图: `[-1, 64, 64, 64]`
- 算子参数: `{'ceil_mode': 0, 'auto_pad': 'NOTSET', 'dilations': [1, 1], 'kernel_shape': [3, 3], 'pads': [1, 1, 1, 1], 'strides': [2, 2], 'storage_order': 0}`
- 量化:
- x: int16, s=3.257e-04, zp=0
- y: int16, s=3.257e-04, zp=0
- 整数计算公式: `yq = max(window)`
- 计算模板: 在窗口内比较 → 取最大值
- 建议硬件资源: Pool / 比较单元

### [2] Conv — /backbone/backbone.1/conv/Conv
- 模块分组: `backbone`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 64, 64]`
- 权重: `onnx::Conv_550_quantized`, shape=`[64, 64, 4, 4]`
- bias: `onnx::Conv_551_quantized`, shape=`[64]`
- 输出特征图: `[-1, 64, 64, 64]`
- 算子参数: `{'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1, 'kernel_shape': [4, 4], 'pads': [1, 1, 2, 2], 'strides': [1, 1]}`
- 量化:
- x: int16, s=3.257e-04, zp=0
- w: int16, s=5.013e-06, zp=0
- y: int16, s=3.615e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `268435456`
- 计算模板: 输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [3] MaxPool — /backbone/backbone.1/pool/MaxPool
- 模块分组: `backbone`
- 计算类型: `POOL`
- 输入特征图: `[-1, 64, 64, 64]`
- 输出特征图: `[-1, 64, 32, 32]`
- 算子参数: `{'ceil_mode': 0, 'auto_pad': 'NOTSET', 'dilations': [1, 1], 'kernel_shape': [3, 3], 'pads': [1, 1, 1, 1], 'strides': [2, 2], 'storage_order': 0}`
- 量化:
- x: int16, s=3.615e-04, zp=0
- y: int16, s=3.615e-04, zp=0
- 整数计算公式: `yq = max(window)`
- 计算模板: 在窗口内比较 → 取最大值
- 建议硬件资源: Pool / 比较单元

### [4] Conv — /backbone/backbone.2/conv/Conv
- 模块分组: `backbone`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 32, 32]`
- 权重: `onnx::Conv_553_quantized`, shape=`[64, 64, 4, 4]`
- bias: `onnx::Conv_554_quantized`, shape=`[64]`
- 输出特征图: `[-1, 64, 32, 32]`
- 算子参数: `{'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1, 'kernel_shape': [4, 4], 'pads': [1, 1, 2, 2], 'strides': [1, 1]}`
- 量化:
- x: int16, s=3.615e-04, zp=0
- w: int16, s=4.184e-06, zp=0
- y: int16, s=3.038e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `67108864`
- 计算模板: 输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [5] MaxPool — /backbone/backbone.2/pool/MaxPool
- 模块分组: `backbone`
- 计算类型: `POOL`
- 输入特征图: `[-1, 64, 32, 32]`
- 输出特征图: `[-1, 64, 16, 16]`
- 算子参数: `{'ceil_mode': 0, 'auto_pad': 'NOTSET', 'dilations': [1, 1], 'kernel_shape': [3, 3], 'pads': [1, 1, 1, 1], 'strides': [2, 2], 'storage_order': 0}`
- 量化:
- x: int16, s=3.038e-04, zp=0
- y: int16, s=3.038e-04, zp=0
- 整数计算公式: `yq = max(window)`
- 计算模板: 在窗口内比较 → 取最大值
- 建议硬件资源: Pool / 比较单元

### [6] Conv — /backbone/backbone.3/conv/Conv
- 模块分组: `backbone`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 16, 16]`
- 权重: `onnx::Conv_556_quantized`, shape=`[64, 64, 4, 4]`
- bias: `onnx::Conv_557_quantized`, shape=`[64]`
- 输出特征图: `[-1, 64, 16, 16]`
- 算子参数: `{'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1, 'kernel_shape': [4, 4], 'pads': [1, 1, 2, 2], 'strides': [1, 1]}`
- 量化:
- x: int16, s=3.038e-04, zp=0
- w: int16, s=3.439e-06, zp=0
- y: int16, s=2.374e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `16777216`
- 计算模板: 输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [7] MaxPool — /backbone/backbone.3/pool/MaxPool
- 模块分组: `backbone`
- 计算类型: `POOL`
- 输入特征图: `[-1, 64, 16, 16]`
- 输出特征图: `[-1, 64, 8, 8]`
- 算子参数: `{'ceil_mode': 0, 'auto_pad': 'NOTSET', 'dilations': [1, 1], 'kernel_shape': [3, 3], 'pads': [1, 1, 1, 1], 'strides': [2, 2], 'storage_order': 0}`
- 量化:
- x: int16, s=2.374e-04, zp=0
- y: int16, s=2.374e-04, zp=0
- 整数计算公式: `yq = max(window)`
- 计算模板: 在窗口内比较 → 取最大值
- 建议硬件资源: Pool / 比较单元

### [8] Conv — /backbone/backbone.4/conv/Conv
- 模块分组: `backbone`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 8, 8]`
- 权重: `onnx::Conv_559_quantized`, shape=`[64, 64, 4, 4]`
- bias: `onnx::Conv_560_quantized`, shape=`[64]`
- 输出特征图: `[-1, 64, 8, 8]`
- 算子参数: `{'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1, 'kernel_shape': [4, 4], 'pads': [1, 1, 2, 2], 'strides': [1, 1]}`
- 量化:
- x: int16, s=2.374e-04, zp=0
- w: int16, s=4.313e-06, zp=0
- y: int16, s=1.637e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `4194304`
- 计算模板: 输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [9] MaxPool — /backbone/backbone.4/pool/MaxPool
- 模块分组: `backbone`
- 计算类型: `POOL`
- 输入特征图: `[-1, 64, 8, 8]`
- 输出特征图: `[-1, 64, 4, 4]`
- 算子参数: `{'ceil_mode': 0, 'auto_pad': 'NOTSET', 'dilations': [1, 1], 'kernel_shape': [3, 3], 'pads': [1, 1, 1, 1], 'strides': [2, 2], 'storage_order': 0}`
- 量化:
- x: int16, s=1.637e-04, zp=0
- y: int16, s=1.637e-04, zp=0
- 整数计算公式: `yq = max(window)`
- 计算模板: 在窗口内比较 → 取最大值
- 建议硬件资源: Pool / 比较单元

### [13] MatMul — /channel_attention/k_proj/MatMul
- 模块分组: `channel_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 16]`
- 权重: `onnx::MatMul_605_quantized`, shape=`[16, 48]`
- 输出特征图: `[-1, 64, 48]`
- 量化:
- x: int16, s=1.637e-04, zp=0
- w: int16, s=9.832e-06, zp=0
- y: int16, s=1.520e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [14] MatMul — /channel_attention/q_proj/MatMul
- 模块分组: `channel_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 16]`
- 权重: `onnx::MatMul_602_quantized`, shape=`[16, 48]`
- 输出特征图: `[-1, 64, 48]`
- 量化:
- x: int16, s=1.637e-04, zp=0
- w: int16, s=9.708e-06, zp=0
- y: int16, s=1.334e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [15] MatMul — /channel_attention/v_proj/MatMul
- 模块分组: `channel_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 16]`
- 权重: `onnx::MatMul_608_quantized`, shape=`[16, 48]`
- 输出特征图: `[-1, 64, 48]`
- 量化:
- x: int16, s=1.637e-04, zp=0
- w: int16, s=9.415e-06, zp=0
- y: int16, s=1.507e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [21] MatMul — /spatial_attention/k_proj/MatMul
- 模块分组: `spatial_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 64]`
- 权重: `onnx::MatMul_592_quantized`, shape=`[64, 48]`
- 输出特征图: `[-1, 16, 48]`
- 量化:
- x: int16, s=1.637e-04, zp=0
- w: int16, s=7.814e-06, zp=0
- y: int16, s=2.761e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [22] MatMul — /spatial_attention/q_proj/MatMul
- 模块分组: `spatial_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 64]`
- 权重: `onnx::MatMul_589_quantized`, shape=`[64, 48]`
- 输出特征图: `[-1, 16, 48]`
- 量化:
- x: int16, s=1.637e-04, zp=0
- w: int16, s=7.803e-06, zp=0
- y: int16, s=2.507e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [23] MatMul — /spatial_attention/v_proj/MatMul
- 模块分组: `spatial_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 64]`
- 权重: `onnx::MatMul_595_quantized`, shape=`[64, 48]`
- 输出特征图: `[-1, 16, 48]`
- 量化:
- x: int16, s=1.637e-04, zp=0
- w: int16, s=7.749e-06, zp=0
- y: int16, s=2.773e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [69] MatMul — /channel_attention/MatMul
- 模块分组: `channel_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 3, 64, 16]`
- 输出特征图: `[-1, 3, 64, 64]`
- 量化:
- x: int16, s=1.905e-04, zp=0
- w: int16, s=2.366e-04, zp=0
- y: int16, s=9.800e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `196608`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [72] MatMul — /spatial_attention/MatMul
- 模块分组: `spatial_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=4.127e-04, zp=0
- w: int16, s=3.973e-04, zp=0
- y: int16, s=0.002299, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `12288`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [73] MatMul — /channel_attention/MatMul_1
- 模块分组: `channel_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 3, 64, 64]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=6.125e-05, zp=0
- w: int16, s=1.507e-04, zp=0
- y: int16, s=0.003347, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `196608`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [76] MatMul — /spatial_attention/MatMul_1
- 模块分组: `spatial_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=1.437e-04, zp=0
- w: int16, s=2.773e-04, zp=0
- y: int16, s=0.002718, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `12288`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [79] MatMul — /channel_attention/out_proj/MatMul
- 模块分组: `channel_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 48]`
- 权重: `onnx::MatMul_614_quantized`, shape=`[48, 16]`
- 输出特征图: `[-1, 64, 16]`
- 量化:
- x: int16, s=0.003347, zp=0
- w: int16, s=9.583e-06, zp=0
- y: int16, s=0.003015, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [82] MatMul — /spatial_attention/out_proj/MatMul
- 模块分组: `spatial_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 48]`
- 权重: `onnx::MatMul_601_quantized`, shape=`[48, 64]`
- 输出特征图: `[-1, 16, 64]`
- 量化:
- x: int16, s=0.002718, zp=0
- w: int16, s=7.900e-06, zp=0
- y: int16, s=0.0018, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [87] MatMul — /cross_attention/q_proj/MatMul
- 模块分组: `cross_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 64]`
- 权重: `onnx::MatMul_615_quantized`, shape=`[64, 48]`
- 输出特征图: `[-1, 16, 48]`
- 量化:
- x: int16, s=8.086e-05, zp=0
- w: int16, s=7.840e-06, zp=0
- y: int16, s=1.267e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [88] MatMul — /cross_attention/k_proj/MatMul
- 模块分组: `cross_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 64]`
- 权重: `onnx::MatMul_618_quantized`, shape=`[64, 48]`
- 输出特征图: `[-1, 16, 48]`
- 量化:
- x: int16, s=1.080e-04, zp=0
- w: int16, s=8.227e-06, zp=0
- y: int16, s=1.174e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [89] MatMul — /cross_attention/v_proj/MatMul
- 模块分组: `cross_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 64]`
- 权重: `onnx::MatMul_621_quantized`, shape=`[64, 48]`
- 输出特征图: `[-1, 16, 48]`
- 量化:
- x: int16, s=1.080e-04, zp=0
- w: int16, s=7.617e-06, zp=0
- y: int16, s=1.102e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [115] MatMul — /cross_attention/MatMul
- 模块分组: `cross_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=2.072e-04, zp=0
- w: int16, s=2.174e-04, zp=0
- y: int16, s=8.655e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `12288`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [117] MatMul — /cross_attention/MatMul_1
- 模块分组: `cross_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=5.409e-05, zp=0
- w: int16, s=1.102e-04, zp=0
- y: int16, s=0.001264, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `12288`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [120] MatMul — /cross_attention/out_proj/MatMul
- 模块分组: `cross_attention`
- 计算类型: `MAC`
- 输入特征图: `[-1, 16, 48]`
- 权重: `onnx::MatMul_627_quantized`, shape=`[48, 64]`
- 输出特征图: `[-1, 16, 64]`
- 量化:
- x: int16, s=0.001264, zp=0
- w: int16, s=8.133e-06, zp=0
- y: int16, s=9.790e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [125] Conv — /output_projection/output_projection.0/Conv
- 模块分组: `head`
- 计算类型: `MAC`
- 输入特征图: `[-1, 64, 4, 4]`
- 权重: `onnx::Conv_562_quantized`, shape=`[48, 64, 4, 4]`
- bias: `onnx::Conv_563_quantized`, shape=`[48]`
- 输出特征图: `[-1, 48, 1, 1]`
- 算子参数: `{'auto_pad': 'NOTSET', 'dilations': [1, 1], 'group': 1, 'kernel_shape': [4, 4], 'pads': [0, 0, 0, 0], 'strides': [1, 1]}`
- 量化:
- x: int16, s=9.282e-05, zp=0
- w: int16, s=4.728e-06, zp=0
- y: int16, s=1.201e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `49152`
- 计算模板: 输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列

### [128] Gemm — /classifier/Gemm
- 模块分组: `head`
- 计算类型: `MAC`
- 输入特征图: `[-1, 48]`
- 权重: `classifier.weight_quantized`, shape=`[10, 48]`
- bias: `classifier.bias_quantized`, shape=`[10]`
- 输出特征图: `[-1, 10]`
- 算子参数: `{'alpha': 1.0, 'beta': 1.0, 'transB': 1, 'transA': 0}`
- 量化:
- x: int16, s=1.201e-04, zp=0
- w: int16, s=1.524e-05, zp=0
- y: int16, s=2.899e-04, zp=0
- 整数计算公式: `acc = Σ(xq * wq), yq = requant(acc + bias)`
- 估算 MAC 数: `480`
- 计算模板: 输入向量/矩阵 × 权重 → MAC 累加 → 加 bias → requant → 输出
- 建议硬件资源: MAC 阵列 / PE 阵列


## 次级计算层：轻量逐元素层
### [24] Relu — /channel_attention/Relu_1
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 64, 3, 16]`
- 量化:
- x: int16, s=1.520e-04, zp=0
- y: int16, s=1.520e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [33] Relu — /channel_attention/Relu
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 16]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=1.334e-04, zp=0
- y: int16, s=1.207e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [34] Relu — /spatial_attention/Relu_1
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=2.761e-04, zp=0
- y: int16, s=2.761e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [43] Relu — /spatial_attention/Relu
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=2.507e-04, zp=0
- y: int16, s=2.437e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [45] Mul — /channel_attention/Mul_1
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 1]`
- 输出特征图: `[-1, 64, 3, 16]`
- 量化:
- x: int16, s=7.430e-04, zp=0
- w: int16, s=7.573e-04, zp=0
- y: int16, s=0.012226, zp=0
- 整数计算公式: `yq ≈ requant(x1q * x2q)`
- 计算模板: 逐元素乘法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [53] Div — /channel_attention/Div_1
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 64, 3, 16]`
- 量化:
- x: int16, s=0.012226, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [55] Mul — /channel_attention/Mul
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 1]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=5.721e-04, zp=0
- w: int16, s=4.775e-04, zp=0
- y: int16, s=0.007044, zp=0
- 整数计算公式: `yq ≈ requant(x1q * x2q)`
- 计算模板: 逐元素乘法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [57] Mul — /spatial_attention/Mul_1
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 1]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=6.228e-04, zp=0
- w: int16, s=0.0025, zp=0
- y: int16, s=0.040177, zp=0
- 整数计算公式: `yq ≈ requant(x1q * x2q)`
- 计算模板: 逐元素乘法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [63] Div — /channel_attention/Div
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 16]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=0.007044, zp=0
- y: int16, s=1.905e-04, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [64] Div — /spatial_attention/Div_1
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=0.040177, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [66] Mul — /spatial_attention/Mul
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 1]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=7.874e-04, zp=0
- w: int16, s=0.001947, zp=0
- y: int16, s=0.043769, zp=0
- 整数计算公式: `yq ≈ requant(x1q * x2q)`
- 计算模板: 逐元素乘法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [70] Div — /spatial_attention/Div
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=0.043769, zp=0
- y: int16, s=4.127e-04, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [71] Div — /channel_attention/Div_2
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 64]`
- 权重: `/cross_attention/Constant_16_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 64, 64]`
- 量化:
- x: int16, s=9.800e-04, zp=0
- y: int16, s=6.125e-05, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [74] Div — /spatial_attention/Div_2
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/cross_attention/Constant_16_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=0.002299, zp=0
- y: int16, s=1.437e-04, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [81] Add — /channel_attention/Add
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 16]`
- 输出特征图: `[-1, 64, 16]`
- 量化:
- x: int16, s=0.003015, zp=0
- w: int16, s=1.637e-04, zp=0
- y: int16, s=0.003034, zp=0
- 整数计算公式: `yq ≈ requant(x1q + x2q)`
- 计算模板: 逐元素加法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [84] Add — /spatial_attention/Add
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 64]`
- 输出特征图: `[-1, 16, 64]`
- 量化:
- x: int16, s=0.0018, zp=0
- w: int16, s=1.637e-04, zp=0
- y: int16, s=0.00178, zp=0
- 整数计算公式: `yq ≈ requant(x1q + x2q)`
- 计算模板: 逐元素加法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [95] Relu — /cross_attention/Relu_1
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=1.174e-04, zp=0
- y: int16, s=1.174e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [97] Relu — /cross_attention/Relu
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=1.267e-04, zp=0
- y: int16, s=1.267e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [106] Mul — /cross_attention/Mul_1
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 1]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=3.938e-04, zp=0
- w: int16, s=4.513e-04, zp=0
- y: int16, s=0.00437, zp=0
- 整数计算公式: `yq ≈ requant(x1q * x2q)`
- 计算模板: 逐元素乘法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [110] Mul — /cross_attention/Mul
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 1]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=5.013e-04, zp=0
- w: int16, s=5.260e-04, zp=0
- y: int16, s=0.007895, zp=0
- 整数计算公式: `yq ≈ requant(x1q * x2q)`
- 计算模板: 逐元素乘法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [111] Div — /cross_attention/Div_1
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=0.00437, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [114] Div — /cross_attention/Div
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=0.007895, zp=0
- y: int16, s=2.072e-04, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [116] Div — /cross_attention/Div_2
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/cross_attention/Constant_16_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=8.655e-04, zp=0
- y: int16, s=5.409e-05, zp=0
- 整数计算公式: `yq ≈ requant(x1q / x2q) 或乘倒数近似`
- 计算模板: 逐元素除法 / 缩放
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [121] Add — /cross_attention/Add
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 64]`
- 输出特征图: `[-1, 16, 64]`
- 量化:
- x: int16, s=9.790e-04, zp=0
- w: int16, s=8.086e-05, zp=0
- y: int16, s=9.094e-04, zp=0
- 整数计算公式: `yq ≈ requant(x1q + x2q)`
- 计算模板: 逐元素加法
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [126] Relu — /output_projection/output_projection.2/Relu
- 模块分组: `head`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 48, 1, 1]`
- 输出特征图: `[-1, 48, 1, 1]`
- 量化:
- x: int16, s=1.201e-04, zp=0
- y: int16, s=1.201e-04, zp=0
- 整数计算公式: `yq = max(xq, 0)`
- 计算模板: 逐元素比较 → 负数清零
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元


## 次级计算层：归约 / 归一化层
### [37] ReduceSum — /channel_attention/ReduceSum_2
- 模块分组: `channel_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 64, 3, 16]`
- 权重: `const_transpose_optimizer`, shape=`[1]`
- 输出特征图: `[-1, 64, 3, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 量化:
- y: int16, s=7.430e-04, zp=0
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [44] ReduceSum — /channel_attention/ReduceSum_3
- 模块分组: `channel_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 64, 3, 16]`
- 权重: `const_transpose_optimizer_token_5`, shape=`[1]`
- 输出特征图: `[-1, 64, 3, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [46] ReduceSum — /channel_attention/ReduceSum
- 模块分组: `channel_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 3, 64, 16]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[-1, 3, 64, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 量化:
- y: int16, s=5.721e-04, zp=0
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [47] ReduceSum — /spatial_attention/ReduceSum_2
- 模块分组: `spatial_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 16, 3, 16]`
- 权重: `const_transpose_optimizer_token_12`, shape=`[1]`
- 输出特征图: `[-1, 16, 3, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 量化:
- y: int16, s=6.228e-04, zp=0
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [54] ReduceSum — /channel_attention/ReduceSum_1
- 模块分组: `channel_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 3, 64, 16]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[-1, 3, 64, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [56] ReduceSum — /spatial_attention/ReduceSum_3
- 模块分组: `spatial_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 16, 3, 16]`
- 权重: `const_transpose_optimizer_token_16`, shape=`[1]`
- 输出特征图: `[-1, 16, 3, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [58] ReduceSum — /spatial_attention/ReduceSum
- 模块分组: `spatial_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[-1, 3, 16, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 量化:
- y: int16, s=7.874e-04, zp=0
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [65] ReduceSum — /spatial_attention/ReduceSum_1
- 模块分组: `spatial_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[-1, 3, 16, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [83] LayerNormalization — /channel_attention/norm/LayerNormalization
- 模块分组: `channel_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 64, 16]`
- 权重: `channel_attention.norm.weight_quantized`, shape=`[16]`
- bias: `channel_attention.norm.bias_quantized`, shape=`[16]`
- 输出特征图: `[-1, 64, 16]`
- 算子参数: `{'axis': -1, 'epsilon': 9.999999747378752e-06, 'stash_type': 1}`
- 量化:
- x: int16, s=0.003034, zp=0
- w: int16, s=3.245e-05, zp=0
- y: int16, s=8.086e-05, zp=0
- 整数计算公式: `先求均值/方差，再做归一化和线性变换`
- 计算模板: 按归一化维度求均值和方差 → 归一化 → 乘权重加偏置
- 建议硬件资源: 归约 + ALU + 控制单元

### [86] LayerNormalization — /spatial_attention/norm/LayerNormalization
- 模块分组: `spatial_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 16, 64]`
- 权重: `spatial_attention.norm.weight_quantized`, shape=`[64]`
- bias: `spatial_attention.norm.bias_quantized`, shape=`[64]`
- 输出特征图: `[-1, 16, 64]`
- 算子参数: `{'axis': -1, 'epsilon': 9.999999747378752e-06, 'stash_type': 1}`
- 量化:
- x: int16, s=0.00178, zp=0
- w: int16, s=3.154e-05, zp=0
- y: int16, s=1.080e-04, zp=0
- 整数计算公式: `先求均值/方差，再做归一化和线性变换`
- 计算模板: 按归一化维度求均值和方差 → 归一化 → 乘权重加偏置
- 建议硬件资源: 归约 + ALU + 控制单元

### [100] ReduceSum — /cross_attention/ReduceSum_2
- 模块分组: `cross_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 16, 3, 16]`
- 权重: `const_transpose_optimizer_token_23`, shape=`[1]`
- 输出特征图: `[-1, 16, 3, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 量化:
- y: int16, s=3.938e-04, zp=0
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [104] ReduceSum — /cross_attention/ReduceSum
- 模块分组: `cross_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[-1, 3, 16, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 量化:
- y: int16, s=5.013e-04, zp=0
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [105] ReduceSum — /cross_attention/ReduceSum_3
- 模块分组: `cross_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 16, 3, 16]`
- 权重: `const_transpose_optimizer_token_27`, shape=`[1]`
- 输出特征图: `[-1, 16, 3, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [109] ReduceSum — /cross_attention/ReduceSum_1
- 模块分组: `cross_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[-1, 3, 16, 1]`
- 算子参数: `{'keepdims': 1, 'noop_with_empty_axes': 0}`
- 整数计算公式: `yq = Σ(xq)`
- 计算模板: 沿指定维度求和
- 建议硬件资源: 归约 + ALU + 控制单元

### [122] LayerNormalization — /cross_attention/norm/LayerNormalization
- 模块分组: `cross_attention`
- 计算类型: `REDUCTION`
- 输入特征图: `[-1, 16, 64]`
- 权重: `cross_attention.norm.weight_quantized`, shape=`[64]`
- bias: `cross_attention.norm.bias_quantized`, shape=`[64]`
- 输出特征图: `[-1, 16, 64]`
- 算子参数: `{'axis': -1, 'epsilon': 9.999999747378752e-06, 'stash_type': 1}`
- 量化:
- x: int16, s=9.094e-04, zp=0
- w: int16, s=3.150e-05, zp=0
- y: int16, s=9.282e-05, zp=0
- 整数计算公式: `先求均值/方差，再做归一化和线性变换`
- 计算模板: 按归一化维度求均值和方差 → 归一化 → 乘权重加偏置
- 建议硬件资源: 归约 + ALU + 控制单元


## 辅助层（主要是地址/布局变换或小型逐元素运算）
### [10] Concat — /Concat
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[2]`
- 权重: `/backbone/backbone.3/pad/Constant_7_output_0`, shape=`[1]`
- 输出特征图: `[3]`
- 算子参数: `{'axis': 0}`
- 计算模板: 按某一维拼接数据
- 建议硬件资源: 地址生成 / 数据重排单元

### [11] Concat — /Concat_1
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[1]`
- 输出特征图: `[4]`
- 算子参数: `{'axis': 0}`
- 计算模板: 按某一维拼接数据
- 建议硬件资源: 地址生成 / 数据重排单元

### [12] Reshape — /Reshape
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 4, 4]`
- 输出特征图: `[-1, 64, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.637e-04, zp=0
- y: int16, s=1.637e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [16] Transpose — /Transpose
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 16]`
- 输出特征图: `[-1, 16, 64]`
- 算子参数: `{'perm': [0, 2, 1]}`
- 量化:
- x: int16, s=1.637e-04, zp=0
- y: int16, s=1.637e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [17] Concat — /channel_attention/Concat_3
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[1]`
- bias: `/cross_attention/Constant_19_output_0`, shape=`[1]`
- 输出特征图: `[3]`
- 算子参数: `{'axis': 0}`
- 计算模板: 按某一维拼接数据
- 建议硬件资源: 地址生成 / 数据重排单元

### [18] Reshape — /channel_attention/Reshape_1
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 48]`
- 权重: `/channel_attention/Concat_1_output_0`, shape=`[4]`
- 输出特征图: `[-1, 64, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.520e-04, zp=0
- y: int16, s=1.520e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [19] Reshape — /channel_attention/Reshape
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 48]`
- 权重: `/channel_attention/Concat_output_0`, shape=`[4]`
- 输出特征图: `[-1, 64, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.334e-04, zp=0
- y: int16, s=1.334e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [20] Reshape — /channel_attention/Reshape_2
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 48]`
- 权重: `/channel_attention/Concat_2_output_0`, shape=`[4]`
- 输出特征图: `[-1, 64, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.507e-04, zp=0
- y: int16, s=1.507e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [25] Transpose — /channel_attention/Transpose
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 3, 64, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=1.334e-04, zp=0
- y: int16, s=1.334e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [26] Transpose — /channel_attention/Transpose_2
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 3, 64, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=1.507e-04, zp=0
- y: int16, s=1.507e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [27] Concat — /spatial_attention/Concat_3
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[1]`
- bias: `/cross_attention/Constant_19_output_0`, shape=`[1]`
- 输出特征图: `[3]`
- 算子参数: `{'axis': 0}`
- 计算模板: 按某一维拼接数据
- 建议硬件资源: 地址生成 / 数据重排单元

### [28] Reshape — /spatial_attention/Reshape_1
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 48]`
- 权重: `/spatial_attention/Concat_1_output_0`, shape=`[4]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=2.761e-04, zp=0
- y: int16, s=2.761e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [29] Reshape — /spatial_attention/Reshape
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 48]`
- 权重: `/spatial_attention/Concat_output_0`, shape=`[4]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=2.507e-04, zp=0
- y: int16, s=2.507e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [30] Reshape — /spatial_attention/Reshape_2
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 48]`
- 权重: `/spatial_attention/Concat_2_output_0`, shape=`[4]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=2.773e-04, zp=0
- y: int16, s=2.773e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [31] Pow — /channel_attention/Pow_1
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 16]`
- 权重: `/channel_attention/Constant_12_output_0`, shape=`[]`
- 输出特征图: `[-1, 64, 3, 16]`
- 量化:
- x: int16, s=1.520e-04, zp=0
- y: int16, s=7.573e-04, zp=0
- 计算模板: 逐元素幂运算
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [32] Abs — /channel_attention/Abs_2
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 64, 3, 16]`
- 量化:
- x: int16, s=1.520e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [35] Transpose — /spatial_attention/Transpose
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=2.507e-04, zp=0
- y: int16, s=2.507e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [36] Transpose — /spatial_attention/Transpose_2
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=2.773e-04, zp=0
- y: int16, s=2.773e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [38] Abs — /channel_attention/Abs_3
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 64, 3, 16]`
- 量化:
- x: int16, s=7.573e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [39] Pow — /channel_attention/Pow
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 16]`
- 权重: `/channel_attention/Constant_12_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=1.207e-04, zp=0
- y: int16, s=4.775e-04, zp=0
- 计算模板: 逐元素幂运算
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [40] Abs — /channel_attention/Abs
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 16]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=1.207e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [41] Pow — /spatial_attention/Pow_1
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 权重: `/channel_attention/Constant_12_output_0`, shape=`[]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=2.761e-04, zp=0
- y: int16, s=0.0025, zp=0
- 计算模板: 逐元素幂运算
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [42] Abs — /spatial_attention/Abs_2
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=2.761e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [48] Clip — /channel_attention/Clip_1
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 64, 3, 1]`
- 权重: `/spatial_attention/Constant_15_output_0`, shape=`[]`
- 输出特征图: `[-1, 64, 3, 1]`
- 计算模板: 逐元素截断到指定范围
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [49] Abs — /channel_attention/Abs_1
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 16]`
- 输出特征图: `[-1, 3, 64, 16]`
- 量化:
- x: int16, s=4.775e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [50] Abs — /spatial_attention/Abs_3
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=0.0025, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [51] Pow — /spatial_attention/Pow
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/channel_attention/Constant_12_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=2.437e-04, zp=0
- y: int16, s=0.001947, zp=0
- 计算模板: 逐元素幂运算
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [52] Abs — /spatial_attention/Abs
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=2.437e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [59] Transpose — /channel_attention/Transpose_3
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 3, 16, 64]`
- 算子参数: `{'perm': [0, 2, 3, 1]}`
- 量化:
- y: int16, s=2.366e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [60] Clip — /channel_attention/Clip
- 模块分组: `channel_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 64, 1]`
- 权重: `/spatial_attention/Constant_15_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 64, 1]`
- 计算模板: 逐元素截断到指定范围
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [61] Clip — /spatial_attention/Clip_1
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 1]`
- 权重: `/spatial_attention/Constant_15_output_0`, shape=`[]`
- 输出特征图: `[-1, 16, 3, 1]`
- 计算模板: 逐元素截断到指定范围
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [62] Abs — /spatial_attention/Abs_1
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=0.001947, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [67] Transpose — /spatial_attention/Transpose_3
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 算子参数: `{'perm': [0, 2, 3, 1]}`
- 量化:
- y: int16, s=3.973e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [68] Clip — /spatial_attention/Clip
- 模块分组: `spatial_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 1]`
- 权重: `/spatial_attention/Constant_15_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 16, 1]`
- 计算模板: 逐元素截断到指定范围
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [75] Transpose — /channel_attention/Transpose_4
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 3, 64, 16]`
- 输出特征图: `[-1, 64, 3, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=0.003347, zp=0
- y: int16, s=0.003347, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [77] Reshape — /channel_attention/Reshape_3
- 模块分组: `channel_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 3, 16]`
- 输出特征图: `[-1, 64, 48]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=0.003347, zp=0
- y: int16, s=0.003347, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [78] Transpose — /spatial_attention/Transpose_4
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=0.002718, zp=0
- y: int16, s=0.002718, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [80] Reshape — /spatial_attention/Reshape_3
- 模块分组: `spatial_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 48]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=0.002718, zp=0
- y: int16, s=0.002718, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [85] Transpose — /Transpose_1
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 16]`
- 输出特征图: `[-1, 16, 64]`
- 算子参数: `{'perm': [0, 2, 1]}`
- 量化:
- x: int16, s=8.086e-05, zp=0
- y: int16, s=8.086e-05, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [90] Concat — /cross_attention/Concat_3
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[1]`
- bias: `/cross_attention/Constant_19_output_0`, shape=`[1]`
- 输出特征图: `[3]`
- 算子参数: `{'axis': 0}`
- 计算模板: 按某一维拼接数据
- 建议硬件资源: 地址生成 / 数据重排单元

### [91] Reshape — /cross_attention/Reshape
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 48]`
- 权重: `/cross_attention/Concat_output_0`, shape=`[4]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.267e-04, zp=0
- y: int16, s=1.267e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [92] Reshape — /cross_attention/Reshape_1
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 48]`
- 权重: `/cross_attention/Concat_1_output_0`, shape=`[4]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.174e-04, zp=0
- y: int16, s=1.174e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [93] Reshape — /cross_attention/Reshape_2
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 48]`
- 权重: `/cross_attention/Concat_2_output_0`, shape=`[4]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=1.102e-04, zp=0
- y: int16, s=1.102e-04, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [94] Transpose — /cross_attention/Transpose
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=1.267e-04, zp=0
- y: int16, s=1.267e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [96] Transpose — /cross_attention/Transpose_2
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=1.102e-04, zp=0
- y: int16, s=1.102e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [98] Pow — /cross_attention/Pow_1
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 权重: `/channel_attention/Constant_12_output_0`, shape=`[]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=1.174e-04, zp=0
- y: int16, s=4.513e-04, zp=0
- 计算模板: 逐元素幂运算
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [99] Abs — /cross_attention/Abs_2
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=1.174e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [101] Pow — /cross_attention/Pow
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 权重: `/channel_attention/Constant_12_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=1.267e-04, zp=0
- y: int16, s=5.260e-04, zp=0
- 计算模板: 逐元素幂运算
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [102] Abs — /cross_attention/Abs
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=1.267e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [103] Abs — /cross_attention/Abs_3
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 量化:
- x: int16, s=4.513e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [107] Clip — /cross_attention/Clip_1
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 16, 3, 1]`
- 权重: `/spatial_attention/Constant_15_output_0`, shape=`[]`
- 输出特征图: `[-1, 16, 3, 1]`
- 计算模板: 逐元素截断到指定范围
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [108] Abs — /cross_attention/Abs_1
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 量化:
- x: int16, s=5.260e-04, zp=0
- 计算模板: 逐元素取绝对值
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [112] Clip — /cross_attention/Clip
- 模块分组: `cross_attention`
- 计算类型: `ELEMENTWISE`
- 输入特征图: `[-1, 3, 16, 1]`
- 权重: `/spatial_attention/Constant_15_output_0`, shape=`[]`
- 输出特征图: `[-1, 3, 16, 1]`
- 计算模板: 逐元素截断到指定范围
- 建议硬件资源: 逐元素 ALU / 标量向量算术单元

### [113] Transpose — /cross_attention/Transpose_3
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 3, 16, 16]`
- 算子参数: `{'perm': [0, 2, 3, 1]}`
- 量化:
- y: int16, s=2.174e-04, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [118] Transpose — /cross_attention/Transpose_4
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 3, 16, 16]`
- 输出特征图: `[-1, 16, 3, 16]`
- 算子参数: `{'perm': [0, 2, 1, 3]}`
- 量化:
- x: int16, s=0.001264, zp=0
- y: int16, s=0.001264, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [119] Reshape — /cross_attention/Reshape_3
- 模块分组: `cross_attention`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 3, 16]`
- 输出特征图: `[-1, 16, 48]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=0.001264, zp=0
- y: int16, s=0.001264, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [123] Transpose — /Transpose_2
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 16, 64]`
- 输出特征图: `[-1, 64, 16]`
- 算子参数: `{'perm': [0, 2, 1]}`
- 量化:
- x: int16, s=9.282e-05, zp=0
- y: int16, s=9.282e-05, zp=0
- 计算模板: 重排维度（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [124] Reshape — /Reshape_1
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 64, 16]`
- 输出特征图: `[-1, 64, 4, 4]`
- 算子参数: `{'allowzero': 0}`
- 量化:
- x: int16, s=9.282e-05, zp=0
- y: int16, s=9.282e-05, zp=0
- 计算模板: 重解释张量形状（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元

### [127] Flatten — /Flatten
- 模块分组: `other`
- 计算类型: `DATA_MOVEMENT`
- 输入特征图: `[-1, 48, 1, 1]`
- 输出特征图: `[-1, 48]`
- 算子参数: `{'axis': 1}`
- 量化:
- x: int16, s=1.201e-04, zp=0
- y: int16, s=1.201e-04, zp=0
- 计算模板: 展平张量（主要是地址/布局变换）
- 建议硬件资源: 地址生成 / 数据重排单元
