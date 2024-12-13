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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ROTARY_POSITION_EMBEDDING_GRAD_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ROTARY_POSITION_EMBEDDING_GRAD_H_
#include <vector>
#include <memory>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/rotary_position_embedding_grad.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class RotaryPositionEmbeddingGradAscend : public pyboost::RotaryPositionEmbeddingGrad {
 public:
  RotaryPositionEmbeddingGradAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : RotaryPositionEmbeddingGrad(std::move(primitive), device_context) {}
  ~RotaryPositionEmbeddingGradAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &dy_tensor, const mindspore::tensor::BaseTensorPtr &cos_tensor,
    const mindspore::tensor::BaseTensorPtr &sin_tensor,
    const std::optional<mindspore::tensor::BaseTensorPtr> &dx_tensor, const mindspore::Int64ImmPtr &mode) override;

  void RotaryPositionEmbeddingGradAscend::Customize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &dy_tensor,
                                                    const BaseTensorPtr &cos_tensor, const BaseTensorPtr &sin_tensor,
                                                    const std::optional<BaseTensorPtr> &dx_tensor,
                                                    const Int64ImmPtr &mode);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ROTARY_POSITION_EMBEDDING_GRAD_H_
