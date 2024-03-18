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

#include "plugin/device/ascend/kernel/pyboost/customize/prod_ext.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/pyboost/pyboost_utils.h"
#include "plugin/device/ascend/kernel/pyboost/aclnn_utils.h"
#include "runtime/device/device_address_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
void ProdExtAscendCall(const std::shared_ptr<OpRunner> &op, const device::DeviceContext *device_context,
                       const TensorPtr &input_tensor, const int64_t &axis, const bool &keep_dims,
                       const TypeId &out_dtype, const TensorPtr &output_tensor) {
  LAUNCH_ACLNN(aclnnProdDim, device_context, op->stream_id(), input_tensor, axis, keep_dims, out_dtype, output_tensor);
}

void ProdExtAllReduceAscendCall(const std::shared_ptr<OpRunner> &op, const device::DeviceContext *device_context,
                                const TensorPtr &input_tensor, const TypeId &out_dtype,
                                const TensorPtr &output_tensor) {
  LAUNCH_ACLNN(aclnnProd, device_context, op->stream_id(), input_tensor, out_dtype, output_tensor);
}
}  // namespace

tensor::TensorPtr ProdExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                                         const std::optional<Int64ImmPtr> &axis, const BoolImmPtr &keep_dims,
                                         const std::optional<Int64ImmPtr> &dtype) {
  OpRunner::InferOpOutput(op, input_tensor, axis, keep_dims, dtype);

  int64_t axis_imm = 0;
  bool is_all_reduce = false;
  if (axis.has_value()) {
    axis_imm = GetValue<int64_t>(axis.value());
  } else {
    is_all_reduce = true;
  }
  const auto keep_dims_imm = GetValue<bool>(keep_dims);

  // Infer funciton has confirmed the actual dtype of output
  TypeId out_dtype = op->output_abs()->GetType()->cast<TensorTypePtr>()->element()->type_id();

  // Create device address for input/output tensors
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  // Async
  if (is_all_reduce) {
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_tensor, out_dtype]() {
      auto device_context = op->device_context();
      // Malloc for input tensors
      PyBoostUtils::MallocOpInputs(device_context, input_tensor);
      // Malloc for output tensors
      PyBoostUtils::MallocOpOutputs(device_context, op->outputs());

      MS_LOG(DEBUG) << op->primitive()->name() << " Call start";
      ProdExtAllReduceAscendCall(op, device_context, input_tensor, out_dtype, op->output(0));
      MS_LOG(DEBUG) << op->primitive()->name() << " Launch end";
    }));
  } else {
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, axis_imm, keep_dims_imm, out_dtype]() {
        auto device_context = op->device_context();
        // Malloc for input tensors
        PyBoostUtils::MallocOpInputs(device_context, input_tensor);
        // Malloc for output tensors
        PyBoostUtils::MallocOpOutputs(device_context, op->outputs());

        MS_LOG(DEBUG) << op->primitive()->name() << " Call start";
        ProdExtAscendCall(op, device_context, input_tensor, axis_imm, keep_dims_imm, out_dtype, op->output(0));
        MS_LOG(DEBUG) << op->primitive()->name() << " Launch end";
      }));
  }
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
