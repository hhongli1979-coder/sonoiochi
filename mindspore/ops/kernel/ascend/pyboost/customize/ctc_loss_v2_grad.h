/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CTC_LOSS_V2_GRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CTC_LOSS_V2_GRAD_H_

#include "kernel/common/pyboost/auto_generate/ctc_loss_v2_grad.h"
#include "ir/tensor.h"
#include "ir/scalar.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr CTCLossV2GradAscendCustomize(
  const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &gradOut_tensor, const BaseTensorPtr &logProbs_tensor,
  const BaseTensorPtr &targets_tensor, const std::optional<ValueTuplePtr> &inputLengths_tensor,
  const std::optional<ValueTuplePtr> &targetLengths_tensor, const BaseTensorPtr &negLogLikelihood_tensor,
  const BaseTensorPtr &logAlpha_tensor, const Int64ImmPtr &blank, const Int64ImmPtr &reduction,
  const BoolImmPtr &zeroInfinity);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CTC_LOSS_V2_GRAD_H_
