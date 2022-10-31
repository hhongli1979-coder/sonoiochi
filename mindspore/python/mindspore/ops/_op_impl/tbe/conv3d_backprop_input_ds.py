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

"""Conv3DBackpropInput op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

conv3d_backprop_input_v2_ds_op_info = TBERegOp("Conv3DBackpropInputV2") \
    .fusion_type("CONVOLUTION") \
    .async_flag(False) \
    .binfile_name("conv3d_backprop_input.so") \
    .compute_cost(10) \
    .kernel_name("conv3d_backprop_input") \
    .partial_flag(True) \
    .dynamic_shape(True) \
    .attr("strides", "required", "listInt", "all") \
    .attr("pads", "required", "listInt", "all") \
    .attr("dilations", "optional", "listInt", "all") \
    .attr("groups", "optional", "int", "all") \
    .attr("format", "optional", "str", "all") \
    .input(0, "input_size", False, "required", "all") \
    .input(1, "filter", False, "required", "all") \
    .input(2, "out_backprop", False, "required", "all") \
    .output(0, "y", True, "required", "all") \
    .dtype_format(DataType.I32_Default, DataType.F16_FRACTAL_Z_3D, DataType.F16_NDC1HWC0, DataType.F16_NDC1HWC0) \
    .dtype_format(DataType.I32_Default, DataType.F16_FRACTAL_Z_3D, DataType.F16_NDC1HWC0, DataType.F32_NDC1HWC0) \
    .get_op_info()


@op_info_register(conv3d_backprop_input_v2_ds_op_info)
def _conv3d_backprop_input_v2_ds_tbe():
    """Conv3DBackpropInput TBE register"""
    return
