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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/ffn_ext.h"
#include "plugin/device/ascend/kernel/pyboost/customize/ffn_ext.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr FFNExtAscend::Call(const BaseTensorPtr &x_tensor, const BaseTensorPtr &weight1_tensor, const BaseTensorPtr &weight2_tensor, const std::optional<ValueTuplePtr> &expertTokens, const std::optional<BaseTensorPtr> &bias1_tensor, const std::optional<BaseTensorPtr> &bias2_tensor, const std::optional<BaseTensorPtr> &scale_tensor, const std::optional<BaseTensorPtr> &offset_tensor, const std::optional<BaseTensorPtr> &deqScale1_tensor, const std::optional<BaseTensorPtr> &deqScale2_tensor, const std::optional<BaseTensorPtr> &antiquant_scale1_tensor, const std::optional<BaseTensorPtr> &antiquant_scale2_tensor, const std::optional<BaseTensorPtr> &antiquant_offset1_tensor, const std::optional<BaseTensorPtr> &antiquant_offset2_tensor, const Int64ImmPtr &activation, const Int64ImmPtr &inner_precise) {
    ProfileMemoryInfo();
    FFNExtAscendCustomize(get_op(), x_tensor, weight1_tensor, weight2_tensor, expertTokens, bias1_tensor, bias2_tensor, scale_tensor, offset_tensor, deqScale1_tensor, deqScale2_tensor, antiquant_scale1_tensor, antiquant_scale2_tensor, antiquant_offset1_tensor, antiquant_offset2_tensor, activation, inner_precise);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, FFNExt);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
