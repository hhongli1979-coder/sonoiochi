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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/quant_batch_matmul.h"
#include "plugin/device/ascend/kernel/pyboost/customize/quant_batch_matmul.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr QuantBatchMatmulAscend::Call(const BaseTensorPtr &x1_tensor, const BaseTensorPtr &x2_tensor, const BaseTensorPtr &scale_tensor, const std::optional<BaseTensorPtr> &offset_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const BoolImmPtr &transpose_x1, const BoolImmPtr &transpose_x2, const Int64ImmPtr &dtype) {
    ProfileMemoryInfo();
    QuantMatmulV3AscendCustomize(get_op(), x1_tensor, x2_tensor, scale_tensor, offset_tensor, bias_tensor, transpose_x1, transpose_x2, dtype);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, QuantBatchMatmul);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
