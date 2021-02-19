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

"""Mask2Argmax op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

mask2_argmax_op_info = TBERegOp("Mask2Argmax") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("mask2_argmax.so") \
    .compute_cost(10) \
    .kernel_name("mask2_argmax") \
    .partial_flag(True) \
    .attr("kernel_size", "required", "listInt", "all") \
    .attr("strides", "required", "listInt", "all") \
    .attr("pad_mode", "required", "str", "all") \
    .attr("originshape", "required", "listInt", "all") \
    .input(0, "x", False, "required", "all") \
    .input(1, "mask", False, "required", "all") \
    .output(0, "argmax", False, "required", "all") \
    .dtype_format(DataType.F16_5HD, DataType.U16_5HD, DataType.F32_5HD) \
    .get_op_info()


@op_info_register(mask2_argmax_op_info)
def _mask2_argmax_tbe():
    """Mask2Argmax TBE register"""
    return
