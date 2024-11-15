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
#include "kernel/ascend/pyboost/customize/move_to.h"

#include <akg/third_party/incubator-tvm/3rdparty/picojson/picojson.h>

#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "transform/graph_ir/op_adapter_base.h"

namespace mindspore {
using mindspore::transform::MoveToMode;
namespace kernel {
namespace pyboost {

constexpr int64_t kAscned = 0;
constexpr int64_t kCPU = 2;

tensor::BaseTensorPtr MoveToAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                            const Int64ImmPtr &to, const BoolImmPtr &blocking) {
  OpRunner::InferOpOutput(op, input_tensor, to, blocking);

  auto stream_id = op->stream_id();
  auto device_context = op->device_context();
  auto to_value = GetValue<int64_t>(to);
  const auto &outputs = op->outputs();
  auto from = kCPU;
  auto input_addr = std::dynamic_pointer_cast<device::DeviceAddressPtr>(input_tensor->device_address());
  if (input_addr != nullptr && input_addr->GetDeviceType() == device::DeviceType::Ascend) {
    from = kAscned;
  }
  if (from == to_value) {
    MS_LOG(EXCEPTION) << "The device type of input is same as the target device of moving.";
  }

  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, outputs);
  auto output_tensor = outputs[0];
  MS_EXCEPTION_IF_NULL(output_tensor);
  auto output_addr = std::dynamic_pointer_cast<device::DeviceAddressPtr>(output_tensor->device_address());
  MS_EXCEPTION_IF_NULL(output_addr);

  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  const auto size = LongToSize(input_tensor->data().nbytes());
  void *host_ptr = nullptr;
  BaseTensorPtr host_tensor = nullptr;
  if (from == kCPU) {
    // Create Input DeviceAddress
    PyBoostUtils::PrepareOpInputs(device_context, stream_id, 0, input_tensor);
    input_addr = std::dynamic_pointer_cast<device::DeviceAddressPtr>(input_tensor->device_address());
    MS_EXCEPTION_IF_NULL(input_addr);
    // No need to set device address for BaseTensor. It is used to store a mapped device ptr which registered to CANN.
    input_tensor->set_device_address(nullptr);

    // Register host pointer to device and record the mapped device pointer to the DeviceAddress.
    host_ptr = input_tensor->data_c();
    host_tensor = input_tensor;
    MS_EXCEPTION_IF_NULL(host_ptr);
    void *mapped_ptr = nullptr;
    device_context->device_res_manager_->RegisterHost(host_ptr, size, &mapped_ptr);
    MS_EXCEPTION_IF_NULL(mapped_ptr);
    input_addr->set_ptr(mapped_ptr);

    PyBoostUtils::MallocOpOutputs(device_context, outputs);
  }
  if (from == kAscned) {
    // No need to set device address for BaseTensor. It is used to store a mapped device ptr which registered to CANN.
    output_tensor->set_device_address(nullptr);
    host_ptr = output_tensor->data_c();
    host_tensor = output_tensor;
    MS_EXCEPTION_IF_NULL(host_ptr);
    void *mapped_ptr = nullptr;
    device_context->device_res_manager_->RegisterHost(host_ptr, size, &mapped_ptr);
    MS_EXCEPTION_IF_NULL(mapped_ptr);
    output_addr->set_ptr(mapped_ptr);
  }

  if (GetValue<bool>(blocking)) {
    LAUNCH_ACLNN_SYNC(aclnnMoveTo, device_context, stream_id, input_addr, output_addr);
    device_context->device_res_manager_->UnregisterHost(host_ptr);
  } else {
    // Asynchronous Move
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, input_addr, output_addr, host_tensor]() {
      auto device_context = op->device_context();
      auto stream_id = op->stream_id();
      LAUNCH_ACLNN_SYNC(aclnnMoveTo, device_context, stream_id, input_addr, output_addr);
      auto data = host_tensor->data_ptr();
      device::CallbackFunc callback_func = [data, device_context]() {
        device_context->device_res_manager_->UnregisterHost(data->data());
        // Clear data automatically.
        MS_LOG(DEBUG) << "callback_func exec, data cnt:" << data.use_count();
      };
      auto callback_ret = device_context->GetKernelExecutor(false)->LaunchCallback(callback_func, stream_id);
      if (!callback_ret) {
        MS_LOG(EXCEPTION) << "LaunchCallback failed";
      }
    }));
  }
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
