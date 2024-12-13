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

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_CUSTOMIZE_SMOOTH_L1_LOSS_ASCEND_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_CUSTOMIZE_SMOOTH_L1_LOSS_ASCEND_H_
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/smooth_l1_loss.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class SmoothL1LossAscend : public pyboost::SmoothL1Loss {
 public:
  SmoothL1LossAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : SmoothL1Loss(std::move(primitive), device_context) {}
  ~SmoothL1LossAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &prediction_tensor,
                                        const mindspore::tensor::BaseTensorPtr &target_tensor,
                                        const mindspore::FP32ImmPtr &beta,
                                        const mindspore::Int64ImmPtr &reduction) override;

  tensor::BaseTensorPtr SmoothL1LossAscend::Customize(const std::shared_ptr<OpRunner> &op,
                                                      const BaseTensorPtr &prediction_tensor,
                                                      const BaseTensorPtr &target_tensor, const FP32ImmPtr &beta,
                                                      const Int64ImmPtr &reduction);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_CUSTOMIZE_SMOOTH_L1_LOSS_ASCEND_H_
