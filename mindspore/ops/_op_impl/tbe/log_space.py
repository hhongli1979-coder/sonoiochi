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

"""LogSpace op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

log_apace_op_info = TBERegOp("LogSpace") \
    .fusion_type("ELEMWISE") \
    .async_flag(False) \
    .binfile_name("log_space_d.so") \
    .compute_cost(10) \
    .kernel_name("log_space_d") \
    .partial_flag(True) \
    .attr("start", "optional", "float", "all") \
    .attr("end", "optional", "float", "all") \
    .attr("steps", "optional", "int", "all", "100") \
    .attr("base", "optional", "float", "all", "1.00") \
    .attr("dtype", "optional", "int", "all", "1") \
    .input(0, "assist", False, "required", "all") \
    .output(0, "y", False, "required", "all") \
    .op_pattern("formatAgnostic") \
    .dtype_format(DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default) \
    .get_op_info()


@op_info_register(log_apace_op_info)
def _log_apace_tbe():
    """LogSpace TBE register"""
    return
