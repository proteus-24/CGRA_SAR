from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass  # 自动生成构造函数
class SMARTConfig:  # 集中存放模型超参数
    """Configuration for the reconstructed SMART SAR ATR model.

    The defaults are chosen to match the paper's MSTAR setting:
    - input size: 128 x 128
    - grayscale input
    - five CNN blocks with 64 channels
    - 3-head softmax-free attention with hidden dim 48
    - final 4 x 4 projection conv producing 48 channels

    Notes on fidelity:
    The paper omits some training/model details. This config follows the
    architecture described in Fig. 2 and the text, while choosing values that
    recover the reported ~0.49 M parameter count for the 128 x 128 setting.
    """

    num_classes: int = 10
    input_channels: int = 1
    input_size: int = 128
    backbone_channels: int = 64  # CNN主干网络每层输出通道数
    num_backbone_blocks: int = 5
    backbone_kernel_size: int = 4  # 前端卷积核大小，可改成4/5/3等
    attention_hidden_dim: int = 48
    attention_heads: int = 3
    attention_power: float = 2.0  # softmax-free注意力里幂归一化使用的指数
    softmax_free: bool = True
    backbone_use_relu: bool = False
    output_channels: int = 48

    def to_dict(self) -> Dict[str, Any]:  # 把配置对象转为字典
        return asdict(self)

    @property
    def final_spatial_dim(self) -> int:  # 返回经过backbone block的最终特征图尺寸
        # 卷积层通过 same padding 保持空间尺寸不变，只有池化层负责降采样
        spatial = self.input_size
        for _ in range(self.num_backbone_blocks):
            spatial = math.floor((spatial + 2 * 1 - 3) / 2 + 1)
        return spatial

    @property
    def token_dim(self) -> int:  # 返回空间token数量
        return self.final_spatial_dim * self.final_spatial_dim

    def validate(self) -> None:  # 参数合法性检查
        if self.input_size <= 0:
            raise ValueError('input_size must be positive.')
        if self.backbone_kernel_size <= 0:
            raise ValueError('backbone_kernel_size must be positive.')
        if self.attention_hidden_dim % self.attention_heads != 0:
            raise ValueError('attention_hidden_dim must be divisible by attention_heads.')
        if self.final_spatial_dim <= 0:
            raise ValueError(
                'The configured input_size is too small for the configured CNN backbone.'
            )


class ConvBlock(nn.Module):  # 卷积块
    """Conv2d -> BatchNorm2d -> optional ReLU -> MaxPool2d.

    The backbone is expected to keep the spatial size unchanged in the conv
    stage, then downsample only in the pooling stage. For odd kernels, that is
    done with symmetric padding. For even kernels such as 4x4, asymmetric
    padding is applied explicitly so the conv output size still matches the
    input size.
    """

    def __init__(  # 构造函数
        self,
        in_channels: int,
        out_channels: int,
        conv_kernel_size: int = 5,
        pool_kernel_size: int = 3,
        pool_stride: int = 2,
        pool_padding: int = 1,
        use_relu: bool = False,
    ) -> None:
        super().__init__()
        if conv_kernel_size <= 0:
            raise ValueError('conv_kernel_size must be positive.')

        if conv_kernel_size % 2 == 1:
            # 奇数卷积核可直接对称 padding，保持 H/W 不变
            self.pad = nn.Identity()
            conv_padding = conv_kernel_size // 2
        else:
            # 偶数卷积核无法用对称 padding 精确保持 same size，改用手动非对称 padding
            pad_before = conv_kernel_size // 2 - 1
            pad_after = conv_kernel_size // 2
            self.pad = nn.ZeroPad2d((pad_before, pad_after, pad_before, pad_after))
            conv_padding = 0

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=conv_kernel_size,
            padding=conv_padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)  # 2D批归一化层
        self.act = nn.ReLU(inplace=True) if use_relu else nn.Identity()
        self.pool = nn.MaxPool2d(  # 最大池化层
            kernel_size=pool_kernel_size,
            stride=pool_stride,
            padding=pool_padding,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向传播
        x = self.pad(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pool(x)
        return x


class SoftmaxFreeMultiHeadAttention(nn.Module):
    """Softmax-free multi-head attention used in SMART.

    This follows Algorithm 1 in the paper:
    1. Apply ReLU to Q and K.
    2. Apply an L1-preserving power normalization with p = 2 by default.
    3. Compute attention as (Q_norm @ K_norm^T) / d_k.
    4. Multiply by V.

    A residual connection and LayerNorm are included because the hardware
    section describes a "Linear and Residual" stage followed by LayerNorm.
    """

    def __init__(
        self,
        query_dim: int,  # Q输入维度
        key_value_dim: Optional[int] = None,  # K, V输入维度
        hidden_dim: int = 48,  # 投影后总隐藏维度
        num_heads: int = 3,
        out_dim: Optional[int] = None,
        power: float = 2.0,  # 幂归一化指数
        softmax_free: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        key_value_dim = key_value_dim or query_dim
        out_dim = out_dim or query_dim
        if hidden_dim % num_heads != 0:
            raise ValueError('hidden_dim must be divisible by num_heads.')

        # 参数保存为成员变量
        self.query_dim = query_dim
        self.key_value_dim = key_value_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads  # 每个head的维度
        self.out_dim = out_dim
        self.power = power
        self.softmax_free = softmax_free
        self.eps = eps

        # Q, K, V的线性投影层，多头拼接后再做一次线性映射到输出维度
        self.q_proj = nn.Linear(query_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(key_value_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(key_value_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    # 线性投影后张量拆成多头格式
    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, tokens, _ = x.shape
        x = x.view(batch_size, tokens, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    # 幂归一化/softmax-free self-attention
    def _power_normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(x)  # 负数截断为0
        l1_norm = x.abs().sum(dim=-1, keepdim=True)  # 计算原始x在最后一维上的l1范数（|Q|_1）
        x_power = x.pow(self.power)  # 每个元素做幂运算（Q^P）
        x_power_l1 = x_power.abs().sum(dim=-1, keepdim=True).clamp_min(self.eps)  # 计算幂运算后的L1范数（|Q^P|_1）
        return l1_norm * x_power / x_power_l1

    def forward(  # 前向传播
        self,
        query_input: torch.Tensor,
        key_value_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if key_value_input is None:  # 如果没给K/V输入，Q作K/V，即自注意力
            key_value_input = query_input

        residual = query_input  # 保存残差

        # 先做线性投影，再拆为多头格式：[B, heads, tokens, head_dim]
        q = self._reshape_heads(self.q_proj(query_input))
        k = self._reshape_heads(self.k_proj(key_value_input))
        v = self._reshape_heads(self.v_proj(key_value_input))

        if self.softmax_free:  # softmax_free
            q = self._power_normalize(q)
            k = self._power_normalize(k)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / float(self.head_dim)
        else:  # standard
            attn_scores = torch.matmul(q, k.transpose(-2, -1))
            attn_scores = attn_scores / math.sqrt(float(self.head_dim))
            attn_scores = torch.softmax(attn_scores, dim=-1)

        out = torch.matmul(attn_scores, v)  # 注意力权重乘V得聚合后输出
        out = out.transpose(1, 2).contiguous().view(  # 维度从 [B, heads, tokens, head_dim] 变成 [B, tokens, heads, head_dim]
            query_input.size(0), query_input.size(1), self.hidden_dim  # reshape为[B, tokens, hidden_dim]
        )
        out = self.out_proj(out)  # 映射到out_dim
        out = self.norm(out + residual)  # 残差链接 + LayerNorm
        return out


class SMARTSARATR(nn.Module):
    """Paper-faithful PyTorch reconstruction of SMART.

    Forward pipeline:
    1. Five shallow CNN backbone blocks.
    2. Spatial self-attention over the 4 x 4 spatial tokens.
    3. Channel self-attention over the 64 feature channels.
    4. Cross attention with Q from the channel branch and K/V from the spatial branch.
    5. Final projection conv block and classifier.
    """

    def __init__(self, config: SMARTConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config  # 存配置

        backbone_blocks = []  # 空列表存放卷积块
        in_channels = config.input_channels  # 初始输入通道
        for _ in range(config.num_backbone_blocks):
            # 每一轮新增一个ConvBlock
            backbone_blocks.append(
                ConvBlock(
                    in_channels=in_channels,
                    out_channels=config.backbone_channels,
                    conv_kernel_size=config.backbone_kernel_size,
                    pool_kernel_size=3,
                    pool_stride=2,
                    pool_padding=1,
                    use_relu=config.backbone_use_relu,
                )
            )
            # 从第二层开始，输入通道固定变为backbone的输出通道数64
            in_channels = config.backbone_channels
        # 把卷积块打包成一个顺序模块
        self.backbone = nn.Sequential(*backbone_blocks)

        # After five stride-2 pooling operations on 128 x 128 input, the feature
        # map becomes 64 x 4 x 4. We keep the token dimension parameterized so
        # the implementation still works for other input sizes divisible by 32.

        # 取出空间token的数量
        token_dim = config.token_dim
        # 空间自注意力
        self.spatial_attention = SoftmaxFreeMultiHeadAttention(
            query_dim=config.backbone_channels,
            key_value_dim=config.backbone_channels,
            hidden_dim=config.attention_hidden_dim,
            num_heads=config.attention_heads,
            out_dim=config.backbone_channels,
            power=config.attention_power,
            softmax_free=config.softmax_free,
        )
        # 通道自注意力
        self.channel_attention = SoftmaxFreeMultiHeadAttention(
            query_dim=token_dim,
            key_value_dim=token_dim,
            hidden_dim=config.attention_hidden_dim,
            num_heads=config.attention_heads,
            out_dim=token_dim,
            power=config.attention_power,
            softmax_free=config.softmax_free,
        )
        # 交叉自注意力
        self.cross_attention = SoftmaxFreeMultiHeadAttention(
            query_dim=config.backbone_channels,
            key_value_dim=config.backbone_channels,
            hidden_dim=config.attention_hidden_dim,
            num_heads=config.attention_heads,
            out_dim=config.backbone_channels,
            power=config.attention_power,
            softmax_free=config.softmax_free,
        )
        # 输出投影
        final_kernel = config.final_spatial_dim
        self.output_projection = nn.Sequential(
            nn.Conv2d(
                config.backbone_channels,
                config.output_channels,
                kernel_size=final_kernel,
                bias=False,
            ),
            nn.BatchNorm2d(config.output_channels),
            nn.ReLU(inplace=True),
        )
        # 最终分类器
        self.classifier = nn.Linear(config.output_channels, config.num_classes)
        # 调用自定义参数初始化函数（训练）
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                if getattr(module, 'weight', None) is not None:
                    nn.init.ones_(module.weight)
                if getattr(module, 'bias', None) is not None:
                    nn.init.zeros_(module.bias)

    #  特征前向，不仅返回最终logits，还返回中间特征
    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.backbone(x)
        batch_size, channels, height, width = x.shape

        spatial_tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        spatial_tokens = self.spatial_attention(spatial_tokens)

        channel_tokens = x.flatten(2)  # [B, C, H*W]
        channel_tokens = self.channel_attention(channel_tokens)

        cross_query = channel_tokens.transpose(1, 2)  # [B, H*W, C]
        fused_tokens = self.cross_attention(cross_query, spatial_tokens)

        fused_map = fused_tokens.transpose(1, 2).reshape(batch_size, channels, height, width)
        projected = self.output_projection(fused_map)
        logits = self.classifier(projected.flatten(1))
        return {
            'backbone': x,
            'spatial_tokens': spatial_tokens,
            'channel_tokens': channel_tokens,
            'fused_map': fused_map,
            'projected': projected,
            'logits': logits,
        }

    # 简化前向forward，只取最终分类结果logits
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)['logits']

    # 模型打印信息时用
    def extra_repr(self) -> str:
        return f'config={self.config.to_dict()}'

    # 直接根据checkpoint里的创建配置模型
    @classmethod
    def from_checkpoint_config(cls, checkpoint: Dict[str, Any]) -> 'SMARTSARATR':
        model_cfg = checkpoint.get('model_config')
        if model_cfg is None:
            raise KeyError('Checkpoint does not contain `model_config`.')
        return cls(SMARTConfig(**model_cfg))


# 参数统计函数
def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


if __name__ == '__main__':
    cfg = SMARTConfig()
    model = SMARTSARATR(cfg)
    dummy = torch.randn(2, cfg.input_channels, cfg.input_size, cfg.input_size)
    outputs = model.forward_features(dummy)
    print('backbone shape:', tuple(outputs['backbone'].shape))
    print('projected shape:', tuple(outputs['projected'].shape))
    print('logits shape:', tuple(outputs['logits'].shape))
    print('parameters:', count_parameters(model))
