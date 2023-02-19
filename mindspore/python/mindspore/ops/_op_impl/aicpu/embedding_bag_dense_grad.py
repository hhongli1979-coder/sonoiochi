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

"""EmbeddingBagDenseGrad op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

embedding_bag_dense_grad_op_info = AiCPURegOp("EmbeddingBagDenseGrad") \
    .fusion_type("OPAQUE") \
    .input(0, "grad", "required") \
    .input(1, "indices", "required") \
    .input(2, "offset", "required") \
    .input(3, "offset2bag", "required") \
    .input(4, "per_sample_weights", "required") \
    .input(5, "bag_size", "required") \
    .input(6, "maximum_indices", "required") \
    .output(0, "y", "required") \
    .attr("scale_grad_by_freq", "bool") \
    .attr("mode", "str") \
    .attr("num_weights", "int") \
    .dtype_format(DataType.F16_Default, DataType.I32_Default, DataType.I32_Default, DataType.I32_Default, DataType.F16_Default, DataType.I32_Default, DataType.I32_Default, DataType.F16_Default) \
    .dtype_format(DataType.F16_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, DataType.I64_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.I32_Default, DataType.I32_Default, DataType.I32_Default, DataType.F32_Default, DataType.I32_Default, DataType.I32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F32_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.I64_Default, DataType.F32_Default) \
    .get_op_info()


@op_info_register(embedding_bag_dense_grad_op_info)
def _embedding_bag_dense_grad_aicpu():
    """EmbeddingBagDenseGrad aicpu register"""
    return
