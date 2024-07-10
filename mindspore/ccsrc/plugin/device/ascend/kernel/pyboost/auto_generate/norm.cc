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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/norm.h"
#include "plugin/device/ascend/kernel/pyboost/customize/norm.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr NormAscend::Call(const BaseTensorPtr &input_x_tensor, const std::optional<ScalarPtr> &ord, const std::optional<ValueTuplePtr> &dim, const BoolImmPtr &keepdim, const std::optional<Int64ImmPtr> &dtype) {
    ProfileMemoryInfo();
    NormAscendCustomize(get_op(), input_x_tensor, ord, dim, keepdim, dtype);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, Norm);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
