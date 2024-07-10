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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/grid_sampler_2d_grad.h"
#include "plugin/device/ascend/kernel/pyboost/customize/grid_sampler_2d_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr> GridSampler2DGradAscend::Call(const BaseTensorPtr &grad_tensor, const BaseTensorPtr &input_x_tensor, const BaseTensorPtr &grid_tensor, const Int64ImmPtr &interpolation_mode, const Int64ImmPtr &padding_mode, const BoolImmPtr &align_corners) {
    ProfileMemoryInfo();
    GridSampler2DGradAscendCustomize(get_op(), grad_tensor, input_x_tensor, grid_tensor, interpolation_mode, padding_mode, align_corners);
    return std::make_tuple(outputs_[0],outputs_[1]);
}
MS_REG_PYBOOST_OP(Ascend, GridSampler2DGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
