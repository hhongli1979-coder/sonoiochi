# Copyright 2020 Huawei Technologies Co., Ltd@op_info_register(maxpool3d_op_info)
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


"""MaxPool3D op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

maxpool3d_op_info = TBERegOp("MaxPool3D") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("max_pool3d.so") \
    .compute_cost(10) \
    .kernel_name("max_pool3d") \
    .partial_flag(True) \
    .attr("ksize", "required", "listInt", "all") \
    .attr("strides", "required", "listInt", "all") \
    .attr("padding", "required", "str", "all") \
    .attr("pads", "required", "listInt", "all") \
    .attr("dilation", "required", "listInt", "all") \
    .attr("ceil_mode", "required", "int", "all") \
    .attr("data_format", "required", "str", "all") \
    .input(0, "x", False, "required", "all") \
    .output(0, "y", False, "required", "all") \
    .op_pattern("dynamicFormat") \
    .dtype_format(DataType.None_None, DataType.None_None) \
    .get_op_info()


@op_info_register(maxpool3d_op_info)
def _maxpool3d_tbe():
    """MAXPOOL3D TBE register"""
    return
