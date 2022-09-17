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

"""AvgPoolGradV1 op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

avg_pool_grad_v1_op_info = TBERegOp("AvgPoolGradV1") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("avg_pool_grad.so") \
    .compute_cost(10) \
    .kernel_name("avg_pool_grad") \
    .dynamic_shape(True) \
    .partial_flag(True) \
    .input(0, "x_origin_shape", False, "required", "all") \
    .input(1, "input_grad", False, "optional", "all") \
    .output(0, "out_grad", True, "required", "all") \
    .attr("ksize", "required", "listInt", "all") \
    .attr("strides", "required", "listInt", "all") \
    .attr("padding", "required", "str", "all") \
    .attr("data_format", "optional", "str", "all") \
    .dtype_format(DataType.I32_Default, DataType.F16_Default,  DataType.F16_Default) \
    .get_op_info()


@op_info_register(avg_pool_grad_v1_op_info)
def _avg_pool_grad_v1_ds_tbe():
    """AvgPoolGradV1 TBE register"""
    return
