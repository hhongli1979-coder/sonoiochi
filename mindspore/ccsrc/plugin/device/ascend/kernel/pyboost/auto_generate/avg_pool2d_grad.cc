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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/avg_pool2d_grad.h"
#include "plugin/device/ascend/kernel/pyboost/customize/avg_pool2d_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr AvgPool2DGradAscend::Call(const BaseTensorPtr &grad_tensor, const BaseTensorPtr &image_tensor, const ValueTuplePtr &kernel_size, const ValueTuplePtr &stride, const ValueTuplePtr &padding, const BoolImmPtr &ceil_mode, const BoolImmPtr &count_include_pad, const std::optional<Int64ImmPtr> &divisor_override) {
    ProfileMemoryInfo();
    AvgPool2DGradAscendCustomize(get_op(), grad_tensor, image_tensor, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, AvgPool2DGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
