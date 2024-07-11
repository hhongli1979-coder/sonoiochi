/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "plugin/device/ascend/kernel/pyboost/auto_generate/weight_quant_batch_matmul.h"
#include "plugin/device/ascend/kernel/pyboost/customize/weight_quant_batch_matmul.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr WeightQuantBatchMatmulAscend::Call(const BaseTensorPtr &x_tensor, const BaseTensorPtr &weight_tensor, const BaseTensorPtr &antiquant_scale_tensor, const std::optional<BaseTensorPtr> &antiquant_offset_tensor, const std::optional<BaseTensorPtr> &quant_scale_tensor, const std::optional<BaseTensorPtr> &quant_offset_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const BoolImmPtr &transpose_x, const BoolImmPtr &transpose_weight, const Int64ImmPtr &antiquant_group_size) {
    ProfileMemoryInfo();
    WeightQuantBatchMatmulV2AscendCustomize(get_op(), x_tensor, weight_tensor, antiquant_scale_tensor, antiquant_offset_tensor, quant_scale_tensor, quant_offset_tensor, bias_tensor, transpose_x, transpose_weight, antiquant_group_size);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, WeightQuantBatchMatmul);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
