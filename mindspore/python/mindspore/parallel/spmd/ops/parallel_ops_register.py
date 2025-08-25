# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
Parallel layout decorator
"""
_DISTRIBUTED_OPS = {}

# mint api register
layout_infer_ops = []
# tensor api register
all_tensor_api_ops = ['Abs', 'AcosExt', 'AcoshExt', 'AddExt', 'AddScalar', 'Addbmm', 'AddcdivExt', 'Addmm', 'Addmv',
                      'Any', 'AnyExt', 'ArgMaxExt', 'ArgMinExt', 'ArgSort', 'AsinExt', 'AsinhExt', 'Atan2Ext',
                      'AtanExt', 'Atanh', 'Baddbmm', 'BincountExt', 'BitwiseAndScalar', 'BitwiseAndTensor',
                      'BitwiseNot', 'BitwiseOrScalar', 'BitwiseOrTensor', 'BitwiseXorScalar', 'BitwiseXorTensor',
                      'Cast', 'Ceil', 'Chunk', 'ClampScalar', 'ClampTensor', 'Clone', 'Cos', 'Cosh', 'CountNonZero',
                      'CumsumExt', 'DiagExt', 'Div', 'DivMod', 'DivMods', 'Divs', 'Dot', 'Equal', 'Erf', 'Erfc', 'Exp',
                      'ExpandAs', 'ExpandDims', 'Expm1', 'FlattenExt', 'Floor', 'FloorDiv', 'FloorDivScalar',
                      'FmodScalar', 'FmodTensor', 'Frac', 'GatherD', 'Gcd', 'Greater', 'GreaterEqual',
                      'GreaterEqualScalar', 'HShrink', 'HistcExt', 'IndexAddExt', 'IndexSelect', 'InplaceAddExt',
                      'InplaceAddsExt', 'InplaceCopy', 'InplaceDiv', 'InplaceDivMod', 'InplaceDivMods', 'InplaceDivs',
                      'InplaceExp', 'InplaceFillDiagonal', 'InplaceFillScalar', 'InplaceFillTensor',
                      'InplaceFloorDivide', 'InplaceFloorDivides', 'InplaceLog', 'InplaceMaskedFillScalar',
                      'InplaceMaskedFillTensor', 'InplaceMul', 'InplaceMuls', 'InplacePut',
                      'InplaceRemainderTensorScalar', 'InplaceRemainderTensorTensor', 'InplaceScatterSrc',
                      'InplaceScatterSrcReduce', 'InplaceScatterValue', 'InplaceScatterValueReduce', 'InplaceSubExt',
                      'InplaceSubScalar', 'IsClose', 'IsFinite', 'IsInf', 'IsNegInf', 'Kthvalue', 'Lerp', 'LerpScalar',
                      'Less', 'LessEqual', 'Log', 'Log10', 'Log1p', 'Log2', 'LogAddExp', 'LogAddExp2', 'LogSumExp',
                      'LogicalAnd', 'LogicalNot', 'LogicalOr', 'LogicalXor', 'MaskedFill', 'MaskedScatter',
                      'MaskedSelect', 'MatMulExt', 'MatrixInverseExt', 'Max', 'MaxDim', 'Maximum', 'MeanExt',
                      'MedianDim', 'MedianExt', 'Min', 'MinDim', 'Minimum', 'Mm', 'Mul', 'Muls', 'NanToNum',
                      'Nansum', 'Narrow', 'Neg', 'NewEmpty', 'NewFull', 'NewOnes', 'NewZeros', 'NotEqual',
                      'Outer', 'Pow', 'PowTensorScalar', 'ProdExt', 'Reciprocal', 'ReduceAll', 'RemainderTensorScalar',
                      'RemainderTensorTensor', 'Repeat', 'RepeatInterleaveInt', 'RepeatInterleaveTensor', 'Reshape',
                      'Roll', 'Round', 'Rsqrt', 'Scatter', 'ScatterAddExt', 'ScatterValue', 'Select', 'SelectExtView',
                      'Sigmoid', 'Sin', 'Sinc', 'Sinh', 'SortExt', 'SplitTensor', 'SplitWithSize', 'Sqrt', 'Square',
                      'Std', 'SubExt', 'SubScalar', 'SumExt', 'TExt', 'Take', 'Tan', 'Tanh', 'Tile', 'TopkExt',
                      'TransposeExtView', 'TrilExt', 'Triu', 'Trunc', 'TypeAs', 'UnstackExtView', 'Var', 'ViewAs',
                      'XLogYScalarOther', 'Xlogy']

layout_infer_reg_ops = []

def register_distributed_op(op_name, op_class):
    """
    Register a distributed operator implementation.

    Args:
        op_name (str): Name of the operator
        op_class (class): Distributed operator implementation class
    """
    global _DISTRIBUTED_OPS
    _DISTRIBUTED_OPS[op_name] = op_class
    layout_infer_ops.append(op_name)
    if op_name in all_tensor_api_ops:
        layout_infer_reg_ops.append(op_name)

def get_distributed_op(op_name):
    """
    Get distributed operator implementation by operator name.

    Args:
        op_name (str): Name of the operator

    Returns:
        object: Distributed operator instance or None if not found
    """
    global _DISTRIBUTED_OPS
    return _DISTRIBUTED_OPS.get(op_name, None)
