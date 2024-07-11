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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/quant_v2.h"
#include "plugin/device/ascend/kernel/pyboost/customize/quant_v2.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr QuantV2Ascend::Call(const BaseTensorPtr &x_tensor, const BaseTensorPtr &scale_tensor, const BaseTensorPtr &offset_tensor, const BoolImmPtr &sqrt_mode, const Int64ImmPtr &rounding_mode, const Int64ImmPtr &dst_type) {
    ProfileMemoryInfo();
    QuantV2AscendCustomize(get_op(), x_tensor, scale_tensor, offset_tensor, sqrt_mode, rounding_mode, dst_type);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, QuantV2);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
