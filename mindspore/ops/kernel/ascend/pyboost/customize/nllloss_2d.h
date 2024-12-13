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

#ifndef MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_CUSTOMIZE_NLLLOSS2D_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_CUSTOMIZE_NLLLOSS2D_H_
#include <vector>
#include <memory>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/nllloss_2d.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class NLLLoss2dAscend : public pyboost::NLLLoss2d {
 public:
  NLLLoss2dAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : NLLLoss2d(std::move(primitive), device_context) {}
  ~NLLLoss2dAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &input_tensor, const mindspore::tensor::BaseTensorPtr &target_tensor,
    const mindspore::tensor::BaseTensorPtr &weight_tensor, const mindspore::Int64ImmPtr &reduction,
    const mindspore::Int64ImmPtr &ignore_index) override;

  std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr> NLLLoss2dAscend::Customize(
    const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &logits_tensor, const BaseTensorPtr &label_tensor,
    const BaseTensorPtr &weight_tensor, const Int64ImmPtr &reduction, const Int64ImmPtr &ignore_index);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_OPS_KERNEL_ASCEND_PYBOOST_CUSTOMIZE_NLLLOSS2D_H_
