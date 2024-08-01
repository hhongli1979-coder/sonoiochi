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

#include "kernel/ascend/pyboost/auto_generate/uniform_ext.h"
#include "mindspore/ops/kernel/ascend/pyboost/customize/uniform_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr UniformExtAscend::Call(const BaseTensorPtr &tensor_tensor, const ScalarPtr &a, const ScalarPtr &b, const BaseTensorPtr &seed_tensor, const BaseTensorPtr &offset_tensor) {
    ProfileMemoryInfo();
    UniformExtAscendCustomize(get_op(), tensor_tensor, a, b, seed_tensor, offset_tensor);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, UniformExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
