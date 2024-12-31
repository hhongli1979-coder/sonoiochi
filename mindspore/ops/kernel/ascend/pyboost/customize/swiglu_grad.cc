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

#include "kernel/ascend/pyboost/customize/swiglu_grad.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "runtime/device/device_address_utils.h"
#include "kernel/common/pyboost/auto_generate/copy.h"
#include "kernel/common/pyboost/auto_generate/view.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::BaseTensorPtr SwigluGradAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                const BaseTensorPtr &grad_input_tensor,
                                                const BaseTensorPtr &input_tensor, const Int64ImmPtr &dim) {
  OpRunner::InferOpOutput(op, grad_input_tensor, input_tensor, dim);
  auto dim_imm = GetValue<int64_t>(dim);
  // Create device address for input/output tensors
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), grad_input_tensor, input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  BaseTensorPtr input_tensor_contiguous = input_tensor;
  BaseTensorPtr grad_input_tensor_contiguous = grad_input_tensor;
  if (!input_tensor->is_contiguous()) {
    MS_LOG(DEBUG) << "For SwigluGrad, input_tensor is not contiguous.";
    auto copy_op = CREATE_PYBOOST_OP(Copy, kAscendDevice);
    copy_op->set_stream_id(op->stream_id());
    input_tensor_contiguous = copy_op->Call(input_tensor);
  }
  if (!grad_input_tensor->is_contiguous()) {
    MS_LOG(DEBUG) << "For SwigluGrad, grad_input_tensor is not contiguous.";
    auto copy_op = CREATE_PYBOOST_OP(Copy, kAscendDevice);
    copy_op->set_stream_id(op->stream_id());
    grad_input_tensor_contiguous = copy_op->Call(grad_input_tensor);
  }
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, grad_input_tensor_contiguous, input_tensor_contiguous, dim_imm]() {
      auto device_context = op->device_context();
      const auto &outputs = op->outputs();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, grad_input_tensor_contiguous, input_tensor_contiguous);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, outputs);
      MS_LOG(DEBUG) << op->primitive()->name() << " Call start";
      LAUNCH_ACLNN(aclnnSwiGluGrad, device_context, op->stream_id(), grad_input_tensor_contiguous,
                   input_tensor_contiguous, dim_imm, outputs[0]);
      MS_LOG(DEBUG) << op->primitive()->name() << " Launch end";
    }));
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
