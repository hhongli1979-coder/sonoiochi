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

"""ApplyAdaMaxD op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType, Format

apply_ada_max_op_info = TBERegOp("ApplyAdaMax") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("apply_ada_max.so") \
    .compute_cost(10) \
    .kernel_name("apply_ada_max") \
    .partial_flag(True) \
    .dynamic_shape(True) \
    .attr("use_locking", "optional", "bool", "all", default_value=False) \
    .input(0, "var", None, "required", None) \
    .input(1, "m", None, "required", None) \
    .input(2, "v", None, "required", None) \
    .input(3, "beta1_power", None, "required", None) \
    .input(4, "lr", None, "required", None) \
    .input(5, "beta1", None, "required", None) \
    .input(6, "beta2", None, "required", None) \
    .input(7, "epsilon", None, "required", None) \
    .input(8, "grad", None, "required", None) \
    .output(0, "var", None, "required", "all") \
    .dtype_format(DataType.F32_None, DataType.F32_None, DataType.F32_None, DataType.F32_None,
                  DataType.F32_None, DataType.F32_None, DataType.F32_None, DataType.F32_None,
                  DataType.F32_None) \
    .unknown_shape_formats(Format.NULL, Format.NULL, Format.NULL, Format.NULL, Format.NULL,
                           Format.NULL, Format.NULL, Format.NULL, Format.NULL) \
    .get_op_info()


@op_info_register(apply_ada_max_op_info)
def _apply_ada_max_ds_tbe():
    """ApplyAdaMaxD TBE register"""
    return
