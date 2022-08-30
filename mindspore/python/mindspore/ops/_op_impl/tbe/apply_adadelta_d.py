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

"""ApplyAdadeltaD op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType, Format

apply_adadelta_d_op_info = TBERegOp("ApplyAdadeltaD") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("apply_adadelta_d.so") \
    .compute_cost(10) \
    .kernel_name("apply_adadelta_d") \
    .partial_flag(True) \
    .dynamic_compile_static(True) \
    .dynamic_rank_support(True) \
    .dynamic_shape(True) \
    .input(0, "var", False, "required", "all") \
    .input(1, "accum", False, "required", "all") \
    .input(2, "accum_update", False, "required", "all") \
    .input(3, "lr", False, "required", "all") \
    .input(4, "rho", False, "required", "all") \
    .input(5, "epsilon", False, "required", "all") \
    .input(6, "grad", False, "required", "all") \
    .output(0, "var", False, "required", "all") \
    .output(1, "accum", False, "required", "all") \
    .output(2, "accum_update", False, "required", "all") \
    .dtype_format(DataType.F16_5HD, DataType.F16_5HD, DataType.F16_5HD, DataType.F16_Default,
                  DataType.F16_Default, DataType.F16_Default, DataType.F16_5HD, DataType.F16_5HD,
                  DataType.F16_5HD, DataType.F16_5HD) \
    .dtype_format(DataType.F16_FracZ, DataType.F16_FracZ, DataType.F16_FracZ, DataType.F16_Default,
                  DataType.F16_Default, DataType.F16_Default, DataType.F16_FracZ, DataType.F16_FracZ,
                  DataType.F16_FracZ, DataType.F16_FracZ) \
    .dtype_format(DataType.F16_C1HWNCoC0, DataType.F16_C1HWNCoC0, DataType.F16_C1HWNCoC0, DataType.F16_Default,
                  DataType.F16_Default, DataType.F16_Default, DataType.F16_C1HWNCoC0, DataType.F16_C1HWNCoC0,
                  DataType.F16_C1HWNCoC0, DataType.F16_C1HWNCoC0) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F16_Default,
                  DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F16_Default,
                  DataType.F16_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_5HD, DataType.F32_5HD, DataType.F32_5HD, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.F32_5HD, DataType.F32_5HD,
                  DataType.F32_5HD, DataType.F32_5HD) \
    .dtype_format(DataType.F32_FracZ, DataType.F32_FracZ, DataType.F32_FracZ, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.F32_FracZ, DataType.F32_FracZ,
                  DataType.F32_FracZ, DataType.F32_FracZ) \
    .dtype_format(DataType.F32_C1HWNCoC0, DataType.F32_C1HWNCoC0, DataType.F32_C1HWNCoC0, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.F32_C1HWNCoC0, DataType.F32_C1HWNCoC0,
                  DataType.F32_C1HWNCoC0, DataType.F32_C1HWNCoC0) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default) \
    .unknown_shape_formats(Format.NC1HWC0, Format.NC1HWC0, Format.NC1HWC0, Format.Default,
                           Format.Default, Format.Default, Format.NC1HWC0, Format.NC1HWC0,
                           Format.NC1HWC0, Format.NC1HWC0) \
    .unknown_shape_formats(Format.FracZ, Format.FracZ, Format.FracZ, Format.Default,
                           Format.Default, Format.Default, Format.FracZ, Format.FracZ,
                           Format.FracZ, Format.FracZ) \
    .unknown_shape_formats(Format.C1HWNCoC0, Format.C1HWNCoC0, Format.C1HWNCoC0, Format.Default,
                           Format.Default, Format.Default, Format.C1HWNCoC0, Format.C1HWNCoC0,
                           Format.C1HWNCoC0, Format.C1HWNCoC0) \
    .unknown_shape_formats(Format.Default, Format.Default, Format.Default, Format.Default,
                           Format.Default, Format.Default, Format.Default, Format.Default,
                           Format.Default, Format.Default) \
    .get_op_info()


@op_info_register(apply_adadelta_d_op_info)
def _apply_adadelta_ds_tbe():
    """ApplyAdadeltaD TBE register"""
    return
