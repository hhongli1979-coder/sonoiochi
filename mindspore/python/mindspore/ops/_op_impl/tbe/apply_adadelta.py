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

"""ApplyAdadeltaD op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType, Format

apply_adadelta_d_op_info = TBERegOp("ApplyAdadelta") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("apply_adadelta.so") \
    .compute_cost(10) \
    .kernel_name("apply_adadelta") \
    .partial_flag(True) \
    .attr("use_locking", "optional", "bool", "all", default_value=False) \
    .dynamic_shape(True) \
    .input(0, "var", False, "required", "all") \
    .input(1, "accum", False, "required", "all") \
    .input(2, "accum_update", False, "required", "all") \
    .input(3, "lr", False, "required", "all") \
    .input(4, "rho", False, "required", "all") \
    .input(5, "epsilon", False, "required", "all") \
    .input(6, "grad", False, "required", "all") \
    .output(0, "var", False, "required", "all") \
    .dtype_format(DataType.F32_None, DataType.F32_None, DataType.F32_None, DataType.F32_None,
                  DataType.F32_None, DataType.F32_None, DataType.F32_None, DataType.F32_None) \
    .unknown_shape_formats(Format.NULL, Format.NULL, Format.NULL, Format.NULL,
                           Format.NULL, Format.NULL, Format.NULL, Format.NULL) \
    .get_op_info()


@op_info_register(apply_adadelta_d_op_info)
def _apply_adadelta_tbe():
    """ApplyAdadeltaD TBE register"""
    return
