/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_FUSED_DEEP_MOE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_FUSED_DEEP_MOE_H_

#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/scalar.h"
#include "runtime/hardware/device_context_manager.h"
#include "mindspore/ccsrc/pyboost/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void FusedDeepMoeAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const TensorPtr &x, const TensorPtr &expert_ids, const TensorPtr &gmm1_permuted_weight, 
  const TensorPtr &gmm1_permuted_weight_scale, const TensorPtr &gmm2_weight, const TensorPtr &gmm2_weight_scale, 
  const Int64ImmPtr &moe_expert_num, const std::optional<TensorPtr> &expert_smooth_scales, 
  const std::optional<TensorPtr> &expert_scales, const std::optional<StringImmPtr> &group_ep, 
  const Int64ImmPtr &ep_rank_size, const Int64ImmPtr &ep_rank_id, const Int64ImmPtr &share_expert_num, 
  const Int64ImmPtr &share_expert_rank_num, const Int64ImmPtr &quant_mode, const Int64ImmPtr &global_bs);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_FUSED_DEEP_MOE_H_
