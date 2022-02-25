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

"""SparseAdd op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_add_op_info = AiCPURegOp("SparseAdd") \
    .fusion_type("OPAQUE") \
    .input(0, "x1_indices", "required") \
    .input(1, "x1_values", "required") \
    .input(2, "x1_shape", "required") \
    .input(3, "x2_indices", "required") \
    .input(4, "x2_values", "required") \
    .input(5, "x2_shape", "required") \
    .input(6, "thresh", "required") \
    .output(0, "sum_indices", "required") \
    .output(1, "sum_values", "required") \
    .output(2, "sum_shape", "required") \
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.F32_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, \
    DataType.F32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I8_Default, DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, \
    DataType.I8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I16_Default, DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, \
    DataType.I16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I32_Default, DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, \
    DataType.I32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.F64_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, \
    DataType.F64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.C64_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, \
    DataType.C64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.C128_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, \
    DataType.C128_Default, DataType.I64_Default) \
    .get_op_info()

@op_info_register(sparse_add_op_info)
def _sparse_add_aicpu():
    """SparseAdd AiCPU register"""
    return
