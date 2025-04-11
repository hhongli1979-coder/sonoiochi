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

#include "mindspore/ccsrc/pyboost/customize/empty_like.h"

#include <memory>
#include <utility>
#include <optional>
#include <string>

#include "utils/ms_context.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "mindspore/ccsrc/runtime/pynative/op_runner.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
std::string GetDeviceName(const BaseTensorPtr &input) {
  std::string device_name;
  auto device_address = std::static_pointer_cast<device::DeviceAddress>(input->device_address());
  if (device_address != nullptr) {
    device_name = device_address->device_name();
    MS_LOG(DEBUG) << "Using input tensor device_name: " << device_name;
  } else {
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    MS_LOG(DEBUG) << "Using default device_name: " << device_name;
  }
  return device_name;
}
}  // namespace
tensor::BaseTensorPtr EmptyLikeCall(const BaseTensorPtr &input, const std::optional<TypeId> &dtype,
                                    const std::optional<std::string> &device) {
  const auto &output_shape = input->shape();
  const auto &real_type = dtype.value_or(input->data_type());
  const auto &device_name = device.value_or(GetDeviceName(input));
  auto device_ctx = runtime::OpRunner::GetDeviceContext(device_name);
  MS_EXCEPTION_IF_NULL(device_ctx);
  std::vector<tensor::BaseTensorPtr> outputs;
  kernel::pyboost::PyBoostUtils::CreateOutputTensor(real_type, output_shape, &outputs);
  kernel::pyboost::PyBoostUtils::PrepareOpOutputs(device_ctx, 0, outputs);
  kernel::pyboost::PyBoostUtils::MallocOpOutputs(device_ctx, outputs);
  return outputs[0];
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
