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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/convolution.h"
#include "plugin/device/ascend/kernel/pyboost/customize/convolution.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr ConvolutionAscend::Call(const BaseTensorPtr &input_tensor, const BaseTensorPtr &weight_tensor, const std::optional<BaseTensorPtr> &bias_tensor, const ValueTuplePtr &stride, const ValueTuplePtr &padding, const ValueTuplePtr &dilation, const BoolImmPtr &transposed, const ValueTuplePtr &output_padding, const Int64ImmPtr &groups) {
    ProfileMemoryInfo();
    ConvolutionAscendCustomize(get_op(), input_tensor, weight_tensor, bias_tensor, stride, padding, dilation, transposed, output_padding, groups);
    return outputs_[0];
}
MS_REG_PYBOOST_OP(Ascend, Convolution);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
