# Copyright 2021 Huawei Technologies Co., Ltd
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

"""BroadcastGradientArgs op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

broad_cast_gradient_args_op_info = AiCPURegOp("BroadcastGradientArgs") \
    .fusion_type("OPAQUE") \
    .input(0, "s0", "required") \
    .input(1, "s1", "required") \
    .output(0, "r0", "required") \
    .output(1, "r1", "required") \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.U32_Default, DataType.U32_Default, DataType.U32_Default, DataType.U32_Default) \
    .dtype_format(DataType.U64_Default, DataType.U64_Default, DataType.U64_Default, DataType.U64_Default) \
    .get_op_info()


@op_info_register(broad_cast_gradient_args_op_info)
def _broad_cast_gradient_args_aicpu():
    """BroadcastGradientArgs AiCPU register"""
    return
