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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ADAMW_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ADAMW_H_

#include <memory>
#include <vector>
#include <tuple>
#include "ir/tensor.h"
#include "ir/value.h"
#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/auto_generate/adamw.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class AdamWAscend : public pyboost::AdamW {
 public:
  AdamWAscend(PrimitivePtr primitive, const DeviceContext *device_context)
      : AdamW(std::move(primitive), device_context) {}
  ~AdamWAscend() = default;

  std::tuple<mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr, mindspore::tensor::BaseTensorPtr> Call(
    const mindspore::tensor::BaseTensorPtr &var_tensor, const mindspore::tensor::BaseTensorPtr &m_tensor,
    const mindspore::tensor::BaseTensorPtr &v_tensor, const mindspore::tensor::BaseTensorPtr &max_v_tensor,
    const mindspore::tensor::BaseTensorPtr &gradient_tensor, const mindspore::tensor::BaseTensorPtr &step_tensor,
    const mindspore::FP32ImmPtr &lr, const mindspore::FP32ImmPtr &beta1, const mindspore::FP32ImmPtr &beta2,
    const mindspore::FP32ImmPtr &decay, const mindspore::FP32ImmPtr &eps, const mindspore::BoolImmPtr &amsgrad,
    const mindspore::BoolImmPtr &maximize) override;

  std::tuple<tensor::BaseTensorPtr, tensor::BaseTensorPtr, tensor::BaseTensorPtr> AdamWAscend::Customize(
    const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &var, const BaseTensorPtr &m, const BaseTensorPtr &v,
    const BaseTensorPtr &max_v, const BaseTensorPtr &grad, const BaseTensorPtr &step, const FP32ImmPtr &lr,
    const FP32ImmPtr &beta1, const FP32ImmPtr &beta2, const FP32ImmPtr &decay, const FP32ImmPtr &epsilon,
    const BoolImmPtr &amsgrad, const BoolImmPtr &maximize);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_ADAMW_H_
