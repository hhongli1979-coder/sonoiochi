# Copyright 2022 Huawei Technologies Co., Ltd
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

"""SparseAddGrad op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType
sparse_add_grad_op_info = AiCPURegOp("SparseAddGrad") \
    .fusion_type("OPAQUE") \
    .input(0, "backprop_val_grad", "required") \
    .input(1, "x1_indices", "required") \
    .input(2, "x2_indices", "required") \
    .input(3, "sum_indices", "required") \
    .output(0, "x1_val_grad", "required") \
    .output(1, "x2_val_grad", "required") \
    .dtype_format(DataType.I8_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I8_Default, DataType.I8_Default) \
    .dtype_format(DataType.I16_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I16_Default, DataType.I16_Default) \
    .dtype_format(DataType.I32_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.F32_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.F64_Default, DataType.F64_Default) \
    .dtype_format(DataType.C64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.C64_Default, DataType.C64_Default) \
    .dtype_format(DataType.C128_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.C128_Default, DataType.C128_Default) \
    .get_op_info()

@op_info_register(sparse_add_grad_op_info)
def _sparse_add_grad_aicpu():
    """SparseAddGrad AiCPU register"""
    return
