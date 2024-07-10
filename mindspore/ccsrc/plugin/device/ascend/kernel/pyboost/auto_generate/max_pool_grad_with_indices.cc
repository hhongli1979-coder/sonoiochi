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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/max_pool_grad_with_indices.h"
#include "plugin/device/ascend/kernel/pyboost/customize/max_pool_grad_with_indices.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr MaxPoolGradWithIndicesAscend::Call(const BaseTensorPtr &x_tensor, const BaseTensorPtr &grad_tensor, const BaseTensorPtr &argmax_tensor, const ValueTuplePtr &kernel_size, const std::optional<ValueTuplePtr> &strides, const ValueTuplePtr &pads, const ValueTuplePtr &dilation, const BoolImmPtr &ceil_mode, const Int64ImmPtr &argmax_type) {
    ProfileMemoryInfo();
    MaxPoolGradWithIndicesAscendCustomize(get_op(), x_tensor, grad_tensor, argmax_tensor, kernel_size, strides, pads, dilation, ceil_mode, argmax_type);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, MaxPoolGradWithIndices);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
