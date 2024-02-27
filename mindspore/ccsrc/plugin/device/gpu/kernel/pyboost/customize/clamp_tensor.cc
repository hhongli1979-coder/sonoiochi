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

#include "plugin/device/gpu/kernel/pyboost/customize/clamp_tensor.h"
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/cast.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/maximum.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/minimum.h"
#include "mindspore/core/ops/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void ClampTensorGPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
                             const std::optional<TensorPtr> &min, const std::optional<TensorPtr> &max) {
  auto device_context = op->device_context();

  MS_LOG(DEBUG) << "Call ClampTensor start";
  const auto &cast = CREATE_PYBOOST_OP(Cast, device_context->device_context_key_.device_name_);
  const auto &maximum = CREATE_PYBOOST_OP(Maximum, device_context->device_context_key_.device_name_);
  const auto &minimum = CREATE_PYBOOST_OP(Minimum, device_context->device_context_key_.device_name_);

  std::vector<AbstractBasePtr> input_abs = {x_tensor->ToAbstract()};
  OpPtr final_node = nullptr;

  TensorPtr output = x_tensor;
  if (min.has_value()) {
    input_abs.emplace_back(min.value()->ToAbstract());
    auto min_tensor = PyBoostUtils::CastTensor(min.value(), x_tensor->Dtype()->type_id(), "CPU");
    output = maximum->Call(output, min_tensor);
    final_node = maximum;
  } else {
    input_abs.emplace_back(std::make_shared<abstract::AbstractNone>());
  }
  if (max.has_value()) {
    input_abs.emplace_back(max.value()->ToAbstract());
    auto max_tensor = PyBoostUtils::CastTensor(max.value(), x_tensor->Dtype()->type_id(), "CPU");
    output = minimum->Call(output, max_tensor);
    final_node = minimum;
  } else {
    input_abs.emplace_back(std::make_shared<abstract::AbstractNone>());
  }

  op->set_input_abs(input_abs);
  op->set_output_abs(final_node->output_abs());
  op->set_outputs({output});
  MS_LOG(DEBUG) << "Call ClampTensor end";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
