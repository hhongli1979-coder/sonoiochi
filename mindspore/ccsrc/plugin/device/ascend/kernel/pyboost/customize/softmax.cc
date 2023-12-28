/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/pyboost/customize/softmax.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "kernel/pyboost/auto_generate/cast.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr SoftmaxAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &x_tensor,
                                         const Int64ImmPtr &axis, const std::optional<TypePtr> &type) {
  MS_LOG(DEBUG) << "Call start";
  MS_EXCEPTION_IF_NULL(x_tensor);
  MS_EXCEPTION_IF_NULL(axis);

  tensor::TensorPtr convert_input = x_tensor;
  if (type.has_value()) {
    auto cast_op = CREATE_PYBOOST_OP(Cast, kAscendDevice);
    convert_input = cast_op->Call(x_tensor, type.value());
  }

  auto output_tensor = std::make_shared<tensor::Tensor>(convert_input->data_type(), convert_input->shape());
  output_tensor->set_lazy_callback([]() { runtime::OpExecutor::GetInstance().WaitAll(); });
  op->SetOutput({output_tensor});
  op->SetOutputAbs(output_tensor->ToAbstract());

  runtime::DeviceAddressUtils::CreateInputAddress(op->device_context(), convert_input, "");
  PrepareOpOutputs(op->device_context(), op->outputs());

  auto axis_value = GetValue<int64_t>(axis);

  // Async
  DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, convert_input, axis_value]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    runtime::DeviceAddressUtils::MallocForInput(device_context, convert_input, "");
    // Malloc for output tensors
    MallocOpOutputs(device_context, outputs);
    auto stream_ptr = device_context->device_res_manager_->GetStream(kDefaultStreamIndex);
    LAUNCH_ACLNN(aclnnSoftmax, device_context, stream_ptr, convert_input, axis_value, outputs[0]);
  }));

  return output_tensor;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
