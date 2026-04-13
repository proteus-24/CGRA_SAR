#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 QDQ ONNX 模型解析成更适合硬件工程师阅读的“逐层计算说明书（增强版 v3）”。

改进点（相对 v2）：
1. 修复 Gemm 输出 shape 推断
2. 总览表增加 bias 列、计算类型列
3. 增加“模型计算摘要”
4. 次级计算层拆成：
   - 轻量逐元素层
   - 归约 / 归一化层
5. 保留默认隐藏原始输入/输出张量名，调试时可通过 --show-debug-tensors 打开
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper, shape_inference


DTYPE_MAP = {
    TensorProto.FLOAT: "float32",
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int8",
    TensorProto.UINT16: "uint16",
    TensorProto.INT16: "int16",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int64",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
    TensorProto.BOOL: "bool",
}

FOCUS_OPS = {
    "Conv", "MatMul", "Gemm", "MaxPool", "AveragePool", "Relu", "Add", "Mul", "Div",
    "LayerNormalization", "ReduceSum", "Concat", "Transpose", "Reshape", "Flatten",
    "Clip", "Abs", "Pow",
}

CORE_COMPUTE_OPS = {"Conv", "MatMul", "Gemm", "MaxPool", "AveragePool"}
SECONDARY_COMPUTE_OPS = {"Relu", "Add", "Mul", "Div", "LayerNormalization", "ReduceSum"}
AUXILIARY_OPS = {"Concat", "Transpose", "Reshape", "Flatten", "Clip", "Abs", "Pow"}

LIGHT_ELEMENTWISE_OPS = {"Relu", "Add", "Mul", "Div"}
REDUCTION_NORM_OPS = {"ReduceSum", "LayerNormalization"}

PASS_THROUGH_FIRST_INPUT = {"Relu", "Clip", "Abs", "LayerNormalization", "Flatten"}


@dataclass
class QuantParam:
    qtype: str
    scale: List[float]
    zero_point: List[int]
    granularity: str
    axis: Optional[int]
    quant_tensor: str


@dataclass
class LayerSummary:
    index: int
    name: str
    op_type: str
    group: str
    category: str  # core / secondary / auxiliary / other
    compute_type: str  # MAC / POOL / ELEMENTWISE / REDUCTION / DATA_MOVEMENT / OTHER
    has_bias: bool
    inputs: List[str]
    outputs: List[str]
    input_shapes: List[List[int]]
    output_shapes: List[List[int]]
    input_dtypes: List[str]
    output_dtypes: List[str]
    attrs: Dict[str, Any]
    input_feature_shape: Optional[List[int]]
    weight_name: Optional[str]
    weight_shape: Optional[List[int]]
    bias_name: Optional[str]
    bias_shape: Optional[List[int]]
    output_feature_shape: Optional[List[int]]
    input_quant: Optional[Dict[str, Any]]
    weight_quant: Optional[Dict[str, Any]]
    output_quant: Optional[Dict[str, Any]]
    macs: Optional[int]
    compute_template: str
    suggested_resource: str
    integer_formula: Optional[str]


def get_attr_dict(node: onnx.NodeProto) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            attrs[a.name] = int(a.i)
        elif a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = float(a.f)
        elif a.type == onnx.AttributeProto.INTS:
            attrs[a.name] = list(a.ints)
        elif a.type == onnx.AttributeProto.FLOATS:
            attrs[a.name] = list(a.floats)
        elif a.type == onnx.AttributeProto.STRING:
            attrs[a.name] = a.s.decode("utf-8", errors="ignore")
        elif a.type == onnx.AttributeProto.STRINGS:
            attrs[a.name] = [x.decode("utf-8", errors="ignore") for x in a.strings]
    return attrs


def get_vi_shape_and_dtype(vi: onnx.ValueInfoProto) -> tuple[list[int], str]:
    tt = vi.type.tensor_type
    shape: List[int] = []
    for d in tt.shape.dim:
        if d.HasField("dim_value"):
            shape.append(int(d.dim_value))
        else:
            shape.append(-1)
    dtype = DTYPE_MAP.get(tt.elem_type, f"tensor_type_{tt.elem_type}")
    return shape, dtype


def try_infer_shapes(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        return shape_inference.infer_shapes(model)
    except Exception:
        return model


def build_basic_maps(model: onnx.ModelProto):
    shape_map: Dict[str, List[int]] = {}
    dtype_map: Dict[str, str] = {}
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        shape, dtype = get_vi_shape_and_dtype(vi)
        shape_map[vi.name] = shape
        dtype_map[vi.name] = dtype

    initializer_map = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    for name, arr in initializer_map.items():
        shape_map[name] = list(arr.shape)
        dtype_map[name] = str(arr.dtype)

    producer_map: Dict[str, onnx.NodeProto] = {}
    consumer_map: Dict[str, List[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for out in node.output:
            producer_map[out] = node
        for inp in node.input:
            consumer_map.setdefault(inp, []).append(node)

    return shape_map, dtype_map, initializer_map, producer_map, consumer_map


def ndarray_to_list(arr: np.ndarray, max_items: int = 16) -> List[Any]:
    flat = arr.reshape(-1)
    return flat[:max_items].tolist() if flat.size > max_items else flat.tolist()


def _matmul_b_shape(node, shape_map, initializer_map, producer_map, memo):
    if len(node.input) < 2:
        return []
    return resolve_tensor_shape(node.input[1], shape_map, initializer_map, producer_map, memo)


def resolve_tensor_shape(name: str, shape_map, initializer_map, producer_map, _memo=None) -> List[int]:
    if _memo is None:
        _memo = {}
    if name in _memo:
        return _memo[name]
    if name in shape_map and shape_map[name]:
        _memo[name] = shape_map[name]
        return shape_map[name]
    if name in initializer_map:
        shp = list(initializer_map[name].shape)
        _memo[name] = shp
        return shp

    prod = producer_map.get(name)
    if prod is None:
        _memo[name] = []
        return []

    attrs = get_attr_dict(prod)

    if prod.op_type in {"QuantizeLinear", "DequantizeLinear"}:
        shp = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)

    elif prod.op_type in PASS_THROUGH_FIRST_INPUT:
        shp = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)

    elif prod.op_type in {"Add", "Mul", "Div", "Pow"}:
        shp = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)

    elif prod.op_type == "Transpose":
        src = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)
        perm = attrs.get("perm")
        if src and perm and len(src) == len(perm):
            shp = [src[i] for i in perm]
        else:
            shp = src

    elif prod.op_type == "Reshape":
        target = []
        if len(prod.input) >= 2 and prod.input[1] in initializer_map:
            target = initializer_map[prod.input[1]].astype(np.int64).tolist()
        shp = target if target else resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)

    elif prod.op_type == "Flatten":
        src = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)
        axis = attrs.get("axis", 1)
        if src:
            left = 1
            right = 1
            for d in src[:axis]:
                left *= (1 if d == -1 else d)
            for d in src[axis:]:
                right *= (1 if d == -1 else d)
            shp = [src[0] if axis > 0 and src[0] == -1 else left, right]
        else:
            shp = []

    elif prod.op_type == "Concat":
        parts = [resolve_tensor_shape(x, shape_map, initializer_map, producer_map, _memo) for x in prod.input]
        shp = parts[0] if parts else []
        axis = attrs.get("axis", 0)
        if shp and all(parts) and 0 <= axis < len(shp):
            shp = list(shp)
            shp[axis] = sum(p[axis] for p in parts if axis < len(p))

    elif prod.op_type == "MatMul":
        a = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)
        b = resolve_tensor_shape(prod.input[1], shape_map, initializer_map, producer_map, _memo) if len(prod.input) >= 2 else []
        if len(a) >= 2 and len(b) >= 2:
            prefix = a[:-2]
            m = a[-2]
            n = b[-1]
            shp = prefix + [m, n]
        else:
            shp = []

    elif prod.op_type == "Gemm":
        a = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)
        b = resolve_tensor_shape(prod.input[1], shape_map, initializer_map, producer_map, _memo) if len(prod.input) >= 2 else []
        transA = attrs.get("transA", 0)
        transB = attrs.get("transB", 0)
        if len(a) == 2 and len(b) == 2:
            m = a[1] if transA else a[0]
            n = b[0] if transB else b[1]
            shp = [m, n]
        else:
            shp = []

    elif prod.op_type == "ReduceSum":
        src = resolve_tensor_shape(prod.input[0], shape_map, initializer_map, producer_map, _memo)
        axes = None
        if len(prod.input) >= 2 and prod.input[1] in initializer_map:
            axes = [int(x) for x in np.array(initializer_map[prod.input[1]]).reshape(-1).tolist()]
        keepdims = attrs.get("keepdims", 1)
        if src and axes is not None:
            rank = len(src)
            norm_axes = []
            for ax in axes:
                norm_axes.append(ax + rank if ax < 0 else ax)
            if keepdims:
                shp = list(src)
                for ax in norm_axes:
                    if 0 <= ax < len(shp):
                        shp[ax] = 1
            else:
                shp = [d for i, d in enumerate(src) if i not in set(norm_axes)]
        else:
            shp = []

    else:
        shp = []

    _memo[name] = shp
    return shp


def resolve_tensor_dtype(name: str, dtype_map, initializer_map, producer_map) -> str:
    if name in dtype_map:
        return dtype_map[name]
    if name in initializer_map:
        return str(initializer_map[name].dtype)
    prod = producer_map.get(name)
    if prod is None:
        return "unknown"
    if prod.op_type == "QuantizeLinear":
        if len(prod.input) >= 3 and prod.input[2] in initializer_map:
            return str(initializer_map[prod.input[2]].dtype)
        return "quantized"
    if prod.op_type == "DequantizeLinear":
        return "float32"
    if prod.op_type in PASS_THROUGH_FIRST_INPUT or prod.op_type in {"Add", "Mul", "Div", "Pow", "Transpose", "Reshape", "Concat", "MatMul", "Gemm", "ReduceSum"}:
        return resolve_tensor_dtype(prod.input[0], dtype_map, initializer_map, producer_map)
    return "unknown"


def read_quant_param_from_dq_or_q(node, initializer_map, dtype_map, producer_map) -> Optional[QuantParam]:
    if node.op_type not in {"QuantizeLinear", "DequantizeLinear"} or len(node.input) < 2:
        return None

    quant_tensor_name = node.output[0] if node.op_type == "QuantizeLinear" else node.input[0]
    if node.input[1] not in initializer_map:
        return None

    scale = initializer_map[node.input[1]]
    if len(node.input) >= 3 and node.input[2] in initializer_map:
        zp = initializer_map[node.input[2]]
        qtype = str(zp.dtype)
    else:
        zp = np.zeros_like(scale, dtype=np.int64)
        qtype = dtype_map.get(quant_tensor_name, "unknown")

    if qtype == "unknown":
        qtype = resolve_tensor_dtype(quant_tensor_name, dtype_map, initializer_map, producer_map)

    axis = get_attr_dict(node).get("axis")
    granularity = "per_tensor" if scale.ndim == 0 or scale.size == 1 else "per_axis"

    return QuantParam(
        qtype=qtype,
        scale=ndarray_to_list(scale.astype(np.float64), max_items=32),
        zero_point=ndarray_to_list(zp.astype(np.int64), max_items=32),
        granularity=granularity,
        axis=axis,
        quant_tensor=quant_tensor_name,
    )


def find_weight_and_bias(node, producer_map, initializer_map):
    weight_name = None
    weight_shape = None
    bias_name = None
    bias_shape = None

    if len(node.input) >= 2:
        prod = producer_map.get(node.input[1])
        if prod and prod.op_type == "DequantizeLinear":
            qname = prod.input[0]
            if qname in initializer_map:
                weight_name = qname
                weight_shape = list(initializer_map[qname].shape)
        elif node.input[1] in initializer_map:
            weight_name = node.input[1]
            weight_shape = list(initializer_map[node.input[1]].shape)

    if len(node.input) >= 3:
        prod = producer_map.get(node.input[2])
        if prod and prod.op_type == "DequantizeLinear":
            qname = prod.input[0]
            if qname in initializer_map:
                bias_name = qname
                bias_shape = list(initializer_map[qname].shape)
        elif node.input[2] in initializer_map:
            bias_name = node.input[2]
            bias_shape = list(initializer_map[node.input[2]].shape)

    return weight_name, weight_shape, bias_name, bias_shape


def quant_of_input_tensor(tensor_name, producer_map, initializer_map, dtype_map):
    prod = producer_map.get(tensor_name)
    if prod and prod.op_type == "DequantizeLinear":
        return read_quant_param_from_dq_or_q(prod, initializer_map, dtype_map, producer_map)
    return None


def quant_of_output_tensor(tensor_name, consumer_map, initializer_map, dtype_map, producer_map):
    for c in consumer_map.get(tensor_name, []):
        if c.op_type == "QuantizeLinear":
            return read_quant_param_from_dq_or_q(c, initializer_map, dtype_map, producer_map)
    return None


def approximate_macs(op_type: str, input_shapes: List[List[int]], output_shapes: List[List[int]], weight_shape: Optional[List[int]], attrs: Dict[str, Any]) -> Optional[int]:
    try:
        if op_type == "Conv" and input_shapes and output_shapes and weight_shape:
            x = input_shapes[0]
            y = output_shapes[0]
            w = weight_shape
            if len(x) != 4 or len(y) != 4 or len(w) != 4:
                return None
            n = 1 if x[0] == -1 else x[0]
            out_n, out_c, out_h, out_w = y
            out_n = n if out_n == -1 else out_n
            _, in_c_per_group, kh, kw = w
            if -1 in [out_n, out_c, out_h, out_w, in_c_per_group, kh, kw]:
                return None
            return int(out_n * out_h * out_w * out_c * in_c_per_group * kh * kw)

        if op_type == "MatMul" and input_shapes and output_shapes:
            a = input_shapes[0]
            y = output_shapes[0]
            if len(a) < 2 or len(y) < 2:
                return None
            k = a[-1]
            if k == -1:
                return None
            out_elems = 1
            for d in y:
                out_elems *= (1 if d == -1 else d)
            return int(out_elems * k)

        if op_type == "Gemm" and input_shapes and output_shapes:
            a = input_shapes[0]
            y = output_shapes[0]
            if len(a) != 2 or len(y) != 2:
                return None
            k = a[1]
            if k == -1:
                return None
            out_elems = 1
            for d in y:
                out_elems *= (1 if d == -1 else d)
            return int(out_elems * k)

    except Exception:
        return None
    return None


def compute_template(op_type: str) -> str:
    mapping = {
        "Conv": "输入窗口 × 卷积核 → MAC 累加 → 加 bias → requant → 输出",
        "MatMul": "输入矩阵 × 权重矩阵 → MAC 累加 → requant → 输出",
        "Gemm": "输入向量/矩阵 × 权重 → MAC 累加 → 加 bias → requant → 输出",
        "MaxPool": "在窗口内比较 → 取最大值",
        "AveragePool": "窗口内求和 → 除以元素个数",
        "Relu": "逐元素比较 → 负数清零",
        "Add": "逐元素加法",
        "Mul": "逐元素乘法",
        "Div": "逐元素除法 / 缩放",
        "LayerNormalization": "按归一化维度求均值和方差 → 归一化 → 乘权重加偏置",
        "ReduceSum": "沿指定维度求和",
        "Concat": "按某一维拼接数据",
        "Transpose": "重排维度（主要是地址/布局变换）",
        "Reshape": "重解释张量形状（主要是地址/布局变换）",
        "Flatten": "展平张量（主要是地址/布局变换）",
        "Clip": "逐元素截断到指定范围",
        "Abs": "逐元素取绝对值",
        "Pow": "逐元素幂运算",
    }
    return mapping.get(op_type, "请根据算子语义补充")


def suggested_resource(op_type: str) -> str:
    if op_type in {"Conv", "MatMul", "Gemm"}:
        return "MAC 阵列 / PE 阵列"
    if op_type in {"MaxPool", "AveragePool"}:
        return "Pool / 比较单元"
    if op_type in {"Relu", "Add", "Mul", "Div", "Clip", "Abs", "Pow"}:
        return "逐元素 ALU / 标量向量算术单元"
    if op_type in {"Transpose", "Reshape", "Flatten", "Concat"}:
        return "地址生成 / 数据重排单元"
    if op_type in {"LayerNormalization", "ReduceSum"}:
        return "归约 + ALU + 控制单元"
    return "通用控制 / 自定义单元"


def guess_group(name: str) -> str:
    lower = (name or "").lower()
    if "backbone" in lower:
        return "backbone"
    if "channel_attention" in lower:
        return "channel_attention"
    if "spatial_attention" in lower:
        return "spatial_attention"
    if "cross_attention" in lower:
        return "cross_attention"
    if "classifier" in lower or "head" in lower or "logits" in lower or "output" in lower:
        return "head"
    return "other"


def category_of(op_type: str) -> str:
    if op_type in CORE_COMPUTE_OPS:
        return "core"
    if op_type in SECONDARY_COMPUTE_OPS:
        return "secondary"
    if op_type in AUXILIARY_OPS:
        return "auxiliary"
    return "other"


def compute_type_of(op_type: str) -> str:
    if op_type in {"Conv", "MatMul", "Gemm"}:
        return "MAC"
    if op_type in {"MaxPool", "AveragePool"}:
        return "POOL"
    if op_type in {"Relu", "Add", "Mul", "Div", "Clip", "Abs", "Pow"}:
        return "ELEMENTWISE"
    if op_type in {"ReduceSum", "LayerNormalization"}:
        return "REDUCTION"
    if op_type in {"Transpose", "Reshape", "Flatten", "Concat"}:
        return "DATA_MOVEMENT"
    return "OTHER"


def integer_formula(op_type: str, in_q: Optional[QuantParam], w_q: Optional[QuantParam], out_q: Optional[QuantParam]) -> Optional[str]:
    all_zp_zero = True
    for q in [in_q, w_q, out_q]:
        if q and any(int(x) != 0 for x in q.zero_point[:8]):
            all_zp_zero = False
            break

    if op_type in {"Conv", "MatMul", "Gemm"}:
        if all_zp_zero:
            return "acc = Σ(xq * wq), yq = requant(acc + bias)"
        return "acc = Σ((xq - zx) * (wq - zw)), yq = requant(acc + bias) + zy"
    if op_type == "Add":
        return "yq ≈ requant(x1q + x2q)"
    if op_type == "Mul":
        return "yq ≈ requant(x1q * x2q)"
    if op_type == "Div":
        return "yq ≈ requant(x1q / x2q) 或乘倒数近似"
    if op_type == "Relu":
        return "yq = max(xq, 0)"
    if op_type == "MaxPool":
        return "yq = max(window)"
    if op_type == "AveragePool":
        return "yq = sum(window) / K"
    if op_type == "ReduceSum":
        return "yq = Σ(xq)"
    if op_type == "LayerNormalization":
        return "先求均值/方差，再做归一化和线性变换"
    return None


def summarize_model(model: onnx.ModelProto) -> Dict[str, Any]:
    model = try_infer_shapes(model)
    shape_map, dtype_map, initializer_map, producer_map, consumer_map = build_basic_maps(model)

    layers: List[LayerSummary] = []
    kept_nodes = [node for node in model.graph.node if node.op_type in FOCUS_OPS]

    for idx, node in enumerate(kept_nodes):
        input_shapes = [resolve_tensor_shape(x, shape_map, initializer_map, producer_map) for x in node.input]
        output_shapes = [resolve_tensor_shape(x, shape_map, initializer_map, producer_map) for x in node.output]
        input_dtypes = [resolve_tensor_dtype(x, dtype_map, initializer_map, producer_map) for x in node.input]
        output_dtypes = [resolve_tensor_dtype(x, dtype_map, initializer_map, producer_map) for x in node.output]
        attrs = get_attr_dict(node)

        weight_name, weight_shape, bias_name, bias_shape = find_weight_and_bias(node, producer_map, initializer_map)

        in_q = quant_of_input_tensor(node.input[0], producer_map, initializer_map, dtype_map) if node.input else None
        w_q = None
        if len(node.input) >= 2:
            prod = producer_map.get(node.input[1])
            if prod and prod.op_type == "DequantizeLinear":
                w_q = read_quant_param_from_dq_or_q(prod, initializer_map, dtype_map, producer_map)
        out_q = quant_of_output_tensor(node.output[0], consumer_map, initializer_map, dtype_map, producer_map) if node.output else None

        macs = approximate_macs(node.op_type, input_shapes, output_shapes, weight_shape, attrs)

        feature_in = input_shapes[0] if input_shapes else None
        feature_out = output_shapes[0] if output_shapes else None

        layers.append(
            LayerSummary(
                index=idx,
                name=node.name or f"{node.op_type}_{idx}",
                op_type=node.op_type,
                group=guess_group(node.name or ""),
                category=category_of(node.op_type),
                compute_type=compute_type_of(node.op_type),
                has_bias=(bias_name is not None),
                inputs=list(node.input),
                outputs=list(node.output),
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes,
                attrs=attrs,
                input_feature_shape=feature_in,
                weight_name=weight_name,
                weight_shape=weight_shape,
                bias_name=bias_name,
                bias_shape=bias_shape,
                output_feature_shape=feature_out,
                input_quant=asdict(in_q) if in_q else None,
                weight_quant=asdict(w_q) if w_q else None,
                output_quant=asdict(out_q) if out_q else None,
                macs=macs,
                compute_template=compute_template(node.op_type),
                suggested_resource=suggested_resource(node.op_type),
                integer_formula=integer_formula(node.op_type, in_q, w_q, out_q),
            )
        )

    core_layers = [asdict(x) for x in layers if x.category == "core"]
    secondary_layers = [asdict(x) for x in layers if x.category == "secondary"]
    auxiliary_layers = [asdict(x) for x in layers if x.category == "auxiliary"]

    elementwise_secondary = [x for x in secondary_layers if x["op_type"] in LIGHT_ELEMENTWISE_OPS]
    reduction_norm_secondary = [x for x in secondary_layers if x["op_type"] in REDUCTION_NORM_OPS]

    model_groups = {"backbone": 0, "channel_attention": 0, "spatial_attention": 0, "cross_attention": 0, "head": 0}
    for x in core_layers:
        model_groups[x["group"]] = model_groups.get(x["group"], 0) + 1

    return {
        "model_inputs": [
            {
                "name": x.name,
                "shape": resolve_tensor_shape(x.name, shape_map, initializer_map, producer_map),
                "dtype": resolve_tensor_dtype(x.name, dtype_map, initializer_map, producer_map),
            }
            for x in model.graph.input
        ],
        "model_outputs": [
            {
                "name": x.name,
                "shape": resolve_tensor_shape(x.name, shape_map, initializer_map, producer_map),
                "dtype": resolve_tensor_dtype(x.name, dtype_map, initializer_map, producer_map),
            }
            for x in model.graph.output
        ],
        "num_focus_layers": len(layers),
        "num_core_layers": len(core_layers),
        "num_secondary_layers": len(secondary_layers),
        "num_auxiliary_layers": len(auxiliary_layers),
        "core_layers": core_layers,
        "secondary_layers": secondary_layers,
        "secondary_elementwise_layers": elementwise_secondary,
        "secondary_reduction_norm_layers": reduction_norm_secondary,
        "auxiliary_layers": auxiliary_layers,
        "model_compute_summary": {
            "backbone_core_layers": model_groups.get("backbone", 0),
            "channel_attention_core_layers": model_groups.get("channel_attention", 0),
            "spatial_attention_core_layers": model_groups.get("spatial_attention", 0),
            "cross_attention_core_layers": model_groups.get("cross_attention", 0),
            "head_core_layers": model_groups.get("head", 0),
            "core_compute_types": {
                "MAC_like_layers": sum(1 for x in core_layers if x["compute_type"] == "MAC"),
                "POOL_like_layers": sum(1 for x in core_layers if x["compute_type"] == "POOL"),
            },
            "secondary_compute_types": {
                "elementwise_layers": len(elementwise_secondary),
                "reduction_norm_layers": len(reduction_norm_secondary),
            },
        },
    }


def _fmt_num(x: Any) -> str:
    try:
        v = float(x)
    except Exception:
        return str(x)
    if v == 0:
        return "0"
    if abs(v) < 1e-3 or abs(v) >= 1e3:
        return f"{v:.3e}"
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _fmt_quant_short(label: str, q: Optional[Dict[str, Any]], lines: List[str]):
    if not q:
        return
    scale = q["scale"]
    zp = q["zero_point"]
    if len(scale) == 1:
        scale_str = _fmt_num(scale[0])
    else:
        head = ", ".join(_fmt_num(s) for s in scale[:4])
        scale_str = f"[{head}, ...]"
    if len(zp) == 1:
        zp_str = str(zp[0])
    else:
        zp_str = f"[{', '.join(str(z) for z in zp[:4])}, ...]"

    extra = ""
    if q["granularity"] != "per_tensor" or q["axis"] is not None:
        extra = f", {q['granularity']}, axis={q['axis']}"
    lines.append(f"- {label}: {q['qtype']}, s={scale_str}, zp={zp_str}{extra}")


def _shape_to_str(shape: Optional[List[int]]) -> str:
    return str(shape) if shape is not None else "-"


def _make_compute_summary(summary_dict: Dict[str, Any]) -> List[str]:
    s = summary_dict["model_compute_summary"]
    lines: List[str] = []
    lines.append("## 模型计算摘要")
    lines.append(f"- backbone 核心层数: `{s['backbone_core_layers']}`")
    lines.append(f"- channel_attention 核心层数: `{s['channel_attention_core_layers']}`")
    lines.append(f"- spatial_attention 核心层数: `{s['spatial_attention_core_layers']}`")
    lines.append(f"- cross_attention 核心层数: `{s['cross_attention_core_layers']}`")
    lines.append(f"- head 核心层数: `{s['head_core_layers']}`")
    lines.append(f"- 核心 MAC 类层数: `{s['core_compute_types']['MAC_like_layers']}`")
    lines.append(f"- 核心 Pool 类层数: `{s['core_compute_types']['POOL_like_layers']}`")
    lines.append(f"- 次级轻量逐元素层数: `{s['secondary_compute_types']['elementwise_layers']}`")
    lines.append(f"- 次级归约/归一化层数: `{s['secondary_compute_types']['reduction_norm_layers']}`")
    lines.append("")
    return lines


def _make_overview_table(core_layers: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    lines.append("## 核心计算层总览表")
    lines.append("| 层号 | 模块 | 算子 | 计算类型 | 输入特征图 | 权重 | bias | 输出特征图 | MAC数 | 资源 |")
    lines.append("|---|---|---|---|---|---|---|---|---:|---|")
    for layer in core_layers:
        weight = _shape_to_str(layer.get("weight_shape")) if layer.get("weight_shape") else "-"
        macs = str(layer.get("macs")) if layer.get("macs") is not None else "-"
        bias = "Y" if layer.get("has_bias") else "-"
        lines.append(
            f"| {layer['index']} | {layer['group']} | {layer['op_type']} | {layer['compute_type']} | "
            f"{_shape_to_str(layer.get('input_feature_shape'))} | {weight} | {bias} | "
            f"{_shape_to_str(layer.get('output_feature_shape'))} | {macs} | {layer['suggested_resource']} |"
        )
    lines.append("")
    return lines


def layer_to_markdown(layer: Dict[str, Any], *, show_debug_tensors: bool = False) -> List[str]:
    lines: List[str] = []
    lines.append(f"### [{layer['index']}] {layer['op_type']} — {layer['name']}")
    lines.append(f"- 模块分组: `{layer['group']}`")
    lines.append(f"- 计算类型: `{layer['compute_type']}`")

    if layer["input_feature_shape"] is not None:
        lines.append(f"- 输入特征图: `{layer['input_feature_shape']}`")
    if layer["weight_name"]:
        lines.append(f"- 权重: `{layer['weight_name']}`, shape=`{layer['weight_shape']}`")
    if layer["bias_name"]:
        lines.append(f"- bias: `{layer['bias_name']}`, shape=`{layer['bias_shape']}`")
    if layer["output_feature_shape"] is not None:
        lines.append(f"- 输出特征图: `{layer['output_feature_shape']}`")

    if layer["attrs"]:
        lines.append(f"- 算子参数: `{layer['attrs']}`")

    if layer["input_quant"] or layer["weight_quant"] or layer["output_quant"]:
        lines.append("- 量化:")
        _fmt_quant_short("x", layer["input_quant"], lines)
        _fmt_quant_short("w", layer["weight_quant"], lines)
        _fmt_quant_short("y", layer["output_quant"], lines)

    if layer["integer_formula"]:
        lines.append(f"- 整数计算公式: `{layer['integer_formula']}`")
    if layer["macs"] is not None:
        lines.append(f"- 估算 MAC 数: `{layer['macs']}`")
    lines.append(f"- 计算模板: {layer['compute_template']}")
    lines.append(f"- 建议硬件资源: {layer['suggested_resource']}")

    if show_debug_tensors:
        lines.append(f"- 原始输入张量: `{layer['inputs']}`")
        lines.append(f"- 原始输出张量: `{layer['outputs']}`")
    lines.append("")
    return lines


def to_markdown(summary: Dict[str, Any], *, show_debug_tensors: bool = False) -> str:
    lines: List[str] = []
    lines.append("# ONNX 硬件视角逐层计算说明书（增强版 v3）\n")

    lines.append("## 模型输入")
    for x in summary["model_inputs"]:
        lines.append(f"- `{x['name']}`: shape={x['shape']}, dtype={x['dtype']}")

    lines.append("\n## 模型输出")
    for x in summary["model_outputs"]:
        lines.append(f"- `{x['name']}`: shape={x['shape']}, dtype={x['dtype']}")

    lines.append("\n## 层统计")
    lines.append(f"- 关注层总数: `{summary['num_focus_layers']}`")
    lines.append(f"- 核心计算层数: `{summary['num_core_layers']}`")
    lines.append(f"- 次级计算层数: `{summary['num_secondary_layers']}`")
    lines.append(f"- 辅助层数: `{summary['num_auxiliary_layers']}`\n")

    lines.extend(_make_compute_summary(summary))
    lines.extend(_make_overview_table(summary["core_layers"]))

    lines.append("## 核心计算层")
    for layer in summary["core_layers"]:
        lines.extend(layer_to_markdown(layer, show_debug_tensors=show_debug_tensors))

    lines.append("\n## 次级计算层：轻量逐元素层")
    for layer in summary["secondary_elementwise_layers"]:
        lines.extend(layer_to_markdown(layer, show_debug_tensors=show_debug_tensors))

    lines.append("\n## 次级计算层：归约 / 归一化层")
    for layer in summary["secondary_reduction_norm_layers"]:
        lines.extend(layer_to_markdown(layer, show_debug_tensors=show_debug_tensors))

    lines.append("\n## 辅助层（主要是地址/布局变换或小型逐元素运算）")
    for layer in summary["auxiliary_layers"]:
        lines.extend(layer_to_markdown(layer, show_debug_tensors=show_debug_tensors))

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="输入 ONNX 模型")
    parser.add_argument("--output-prefix", type=str, default="onnx_hw_parse", help="输出前缀")
    parser.add_argument("--show-debug-tensors", action="store_true", help="在 Markdown 中显示原始输入/输出张量名")
    args = parser.parse_args()

    model = onnx.load(args.model)
    summary = summarize_model(model)

    prefix = Path(args.output_prefix)
    json_file = Path(str(prefix) + "_hw_friendly_summary_v3.json")
    md_file = Path(str(prefix) + "_hw_friendly_summary_v3.md")

    json_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_file.write_text(to_markdown(summary, show_debug_tensors=args.show_debug_tensors), encoding="utf-8")

    print(f"[OK] JSON saved to: {json_file}")
    print(f"[OK] Markdown saved to: {md_file}")


if __name__ == "__main__":
    main()
