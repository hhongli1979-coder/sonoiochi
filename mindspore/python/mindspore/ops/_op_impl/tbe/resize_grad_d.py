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

"""ResizeGradD op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

resize_grad_d_op_info = TBERegOp("ResizeGradD") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("resize_grad_d.so") \
    .compute_cost(10) \
    .kernel_name("resize_grad_d") \
    .partial_flag(True) \
    .attr("original_size", "required", "listInt", "all") \
    .attr("roi", "optional", "listInt", "all", "[]") \
    .attr("scales", "optional", "listFloat", "all", "[]") \
    .attr("coordinate_transformation_mode", "optional", "str", "all", "half_pixel") \
    .attr("cubic_coeff_a", "optional", "float", "all", "-0.75") \
    .attr("exclude_outside", "optional", "int", "all", "0") \
    .attr("extrapolation_value", "optional", "float", "all", "0.0") \
    .attr("mode", "optional", "str", "all", "nearest") \
    .attr("nearest_mode", "optional", "str", "all", "round_prefer_floor") \
    .input(0, "grads", False, "required", "all") \
    .output(0, "y", False, "required", "all") \
    .dtype_format(DataType.F16_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default) \
    .get_op_info()


@op_info_register(resize_grad_d_op_info)
def _resize_grad_d_tbe():
    """ResizeGradD TBE register"""
    return
