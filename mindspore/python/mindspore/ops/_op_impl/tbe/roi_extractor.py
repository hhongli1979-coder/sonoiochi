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

"""RoiExtractor op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

roi_extractor_op_info = TBERegOp("RoiExtractor") \
    .fusion_type("ELEMWISE") \
    .async_flag(False) \
    .binfile_name("roi_extractor.so") \
    .compute_cost(10) \
    .kernel_name("roi_extractor") \
    .partial_flag(True) \
    .op_pattern("formatAgnostic") \
    .attr("finest_scale", "optional", "int", "all", "56") \
    .attr("roi_scale_factor", "optional", "float", "all", "0") \
    .attr("spatial_scale", "optional", "listFloat", "all", "[4, 8, 16, 32]") \
    .attr("pooled_height", "optional", "int", "all", "7") \
    .attr("pooled_width", "optional", "int", "all", "7") \
    .attr("sample_num", "optional", "int", "all", "0") \
    .attr("pool_mode", "optional", "str", "all", "avg") \
    .attr("aligned", "optional", "bool", "all", "True") \
    .input(0, "features", False, "dynamic", "all") \
    .input(1, "rois", False, "required", "all") \
    .output(0, "y", False, "required", "all") \
    .dtype_format(DataType.F16_5HD, DataType.F16_Default, DataType.F16_5HD) \
    .dtype_format(DataType.F32_5HD, DataType.F32_Default, DataType.F32_5HD) \
    .get_op_info()


@op_info_register(roi_extractor_op_info)
def _roi_extractor_op_info_tbe():
    """RoiExtractor TBE register"""
    return
