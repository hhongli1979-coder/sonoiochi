# Copyright 2021 Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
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

"""sparse split op"""
from mindspore.ops.op_info_register import op_info_register, CpuRegOp, DataType

sparse_split_op_info = CpuRegOp("SparseSplit") \
    .input(0, "split_dim", "required") \
    .input(1, "indices", "required") \
    .input(2, "values", "required") \
    .input(3, "shape", "required") \
    .output(0, "y_indices", "dynamic") \
    .output(1, "y_values", "dynamic") \
    .output(2, "y_shape", "dynamic") \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, DataType.I64_Default, DataType.I8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, DataType.I64_Default, DataType.I16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, DataType.I64_Default, DataType.I32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U8_Default, DataType.I64_Default, DataType.I64_Default, DataType.U8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U16_Default, DataType.I64_Default, DataType.I64_Default, DataType.U16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U32_Default, DataType.I64_Default, DataType.I64_Default, DataType.U32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U64_Default, DataType.I64_Default, DataType.I64_Default, DataType.U64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, DataType.I64_Default, DataType.F16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.I64_Default, DataType.C64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.I64_Default, DataType.C128_Default, DataType.I64_Default) \
    .get_op_info()


@op_info_register(sparse_split_op_info)
def _sparse_split_cpu():
    """SparseSplit cpu register"""
    return
