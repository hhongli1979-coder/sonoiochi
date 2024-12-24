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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BCE_WITH_LOGITS_BACKWARD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BCE_WITH_LOGITS_BACKWARD_H_
#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/binary_cross_entropy_with_logits_backward.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class BinaryCrossEntropyWithLogitsBackwardAscend : public pyboost::BinaryCrossEntropyWithLogitsBackward {
 public:
  BinaryCrossEntropyWithLogitsBackwardAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : BinaryCrossEntropyWithLogitsBackward(std::move(primitive), device_context) {}
  ~BinaryCrossEntropyWithLogitsBackwardAscend() = default;

  mindspore::tensor::BaseTensorPtr Call(const mindspore::tensor::BaseTensorPtr &grad_output_tensor,
                                        const mindspore::tensor::BaseTensorPtr &input_tensor,
                                        const mindspore::tensor::BaseTensorPtr &target_tensor,
                                        const std::optional<mindspore::tensor::BaseTensorPtr> &weight_tensor,
                                        const std::optional<mindspore::tensor::BaseTensorPtr> &posWeight_tensor,
                                        const mindspore::Int64ImmPtr &reduction) override;

  tensor::BaseTensorPtr Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &grad_output_tensor,
                                  const BaseTensorPtr &input_tensor, const BaseTensorPtr &target_tensor,
                                  const std::optional<BaseTensorPtr> &weight_tensor,
                                  const std::optional<BaseTensorPtr> &posWeight_tensor, const Int64ImmPtr &reduction);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif
// MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_BCE_WITH_LOGITS_BACKWARD_H_
