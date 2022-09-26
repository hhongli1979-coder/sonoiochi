# Copyright 2020 Huawei Technologies Co., Ltd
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

"""Cast op"""
import itertools
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

cast_op_info = AiCPURegOp("Cast") \
    .fusion_type("OPAQUE") \
    .input(0, "x", "required") \
    .output(0, "y", "required") \

data_type_normal = [DataType.I8_Default, DataType.I16_Default, DataType.I32_Default, \
DataType.I64_Default, DataType.U8_Default, DataType.U16_Default, DataType.U32_Default, \
DataType.U64_Default, DataType.BOOL_Default, DataType.F16_Default, \
DataType.F32_Default, DataType.F64_Default]

data_type_normal_nof16 = [DataType.I8_Default, DataType.I16_Default, DataType.I32_Default, \
DataType.I64_Default, DataType.U8_Default, DataType.U16_Default, DataType.U32_Default, \
DataType.U64_Default, DataType.BOOL_Default, DataType.F32_Default, DataType.F64_Default]

data_type_complex = [DataType.C64_Default, DataType.C128_Default]

for x, y in itertools.product(data_type_normal, data_type_normal):
    cast_op_info = cast_op_info.dtype_format(x, y)

for x, y in itertools.product(data_type_normal_nof16, data_type_complex):
    cast_op_info = cast_op_info.dtype_format(x, y)

for x, y in itertools.product(data_type_complex, data_type_complex):
    cast_op_info = cast_op_info.dtype_format(x, y)

cast_op_info = cast_op_info.get_op_info()


@op_info_register(cast_op_info)
def _cast_aicpu():
    """Cast AiCPU register"""
    return
  