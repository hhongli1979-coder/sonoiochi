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
#include "mindapi/utils/tensor_utils.h"
#include <vector>
#include "ir/tensor.h"
#include "utils/ms_context.h"
#include "mindspore/ops/kernel/common/pyboost/pyboost_utils.h"
#include "runtime/pynative/op_runner.h"
#include "runtime/device/device_address_utils.h"

namespace mindspore::api {
Tensor Empty(TypeId dtype, const ShapeVector &shape) {
  Tensor tensor_output(dtype, shape);
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_target = context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  auto device_context = runtime::OpRunner::GetDeviceContext(device_target);
  auto stream_id = kernel::pyboost::PyBoostUtils::cur_stream_id();
  std::vector<tensor::BaseTensorPtr> temp_tensor{tensor_output.impl()->cast<tensor::BaseTensorPtr>()};
  runtime::DeviceAddressUtils::CreateOutputTensorAddress(device_context, stream_id, temp_tensor);
  runtime::DeviceAddressUtils::MallocForOutputs(device_context, temp_tensor);
  return tensor_output;
}
}  // namespace mindspore::api
