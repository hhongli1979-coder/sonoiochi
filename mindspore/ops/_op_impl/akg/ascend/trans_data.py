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

"""TransData op"""
from mindspore.ops.op_info_register import op_info_register, AkgAscendRegOp, DataType as DT

op_info = AkgAscendRegOp("TransData") \
    .fusion_type("OPAQUE") \
    .input(0, "src") \
    .output(0, "dst") \
    .attr("src_format", "required", "str") \
    .attr("dst_format", "required", "str") \
    .attr("output_shape", "required", "listInt") \
    .dtype_format(DT.F16_Default, DT.F16_FracNZ) \
    .dtype_format(DT.F32_Default, DT.F32_FracNZ) \
    .dtype_format(DT.F16_FracNZ, DT.F16_Default) \
    .dtype_format(DT.F32_FracNZ, DT.F32_Default) \
    .get_op_info()

@op_info_register(op_info)
def _trans_data_akg():
    """TransData AutoDiff register"""
    return
