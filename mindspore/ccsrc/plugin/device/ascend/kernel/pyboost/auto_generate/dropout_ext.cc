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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/dropout_ext.h"
#include "plugin/device/ascend/kernel/pyboost/customize/dropout_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> DropoutExtAscend::Call(const BaseTensorPtr &input_tensor, const FP32ImmPtr &p, const BaseTensorPtr &seed_tensor, const BaseTensorPtr &offset_tensor) {
    ProfileMemoryInfo();
    DropoutExtAscendCustomize(get_op(), input_tensor, p, seed_tensor, offset_tensor);
    return std::make_tuple(outputs_[0],outputs_[1]);
}
MS_REG_PYBOOST_OP(Ascend, DropoutExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
