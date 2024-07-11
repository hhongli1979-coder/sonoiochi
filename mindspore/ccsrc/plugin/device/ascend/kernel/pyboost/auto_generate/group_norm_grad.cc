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

#include "plugin/device/ascend/kernel/pyboost/auto_generate/group_norm_grad.h"
#include "plugin/device/ascend/kernel/pyboost/customize/group_norm_grad.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> GroupNormGradAscend::Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor, const BaseTensorPtr &mean_tensor, const BaseTensorPtr &rstd_tensor, const BaseTensorPtr &gamma_opt_tensor, const Int64ImmPtr &num_groups, const BoolImmPtr &dx_is_require, const BoolImmPtr &dgamma_is_require, const BoolImmPtr &dbeta_is_require) {
    ProfileMemoryInfo();
    GroupNormGradAscendCustomize(get_op(), dy_tensor, x_tensor, mean_tensor, rstd_tensor, gamma_opt_tensor, num_groups, dx_is_require, dgamma_is_require, dbeta_is_require);
    return std::make_tuple(outputs_[0],outputs_[1],outputs_[2]);
}
MS_REG_PYBOOST_OP(Ascend, GroupNormGrad);

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
