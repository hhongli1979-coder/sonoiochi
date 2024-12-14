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
#include "plugin/device/ascend/hal/device/ascend_pin_mem_pool.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "transform/graph_ir/op_adapter_base.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

constexpr int64_t kAscned = 0;
constexpr int64_t kCPU = 2;
constexpr int64_t kMemAlignment = 4096;

namespace {
void *AllocHostPinMemory(size_t size, bool alloc_from_pool) {
  void *host_pin_ptr = nullptr;
  if (alloc_from_pool) {
    host_pin_ptr = device::ascend::AscendPinMemPool::GetInstance().AllocPinMem(size);
  } else {
#if defined(_WIN32) || defined(_WIN64)
    host_pin_ptr = memalign(kMemAlignment, size);
    if (host_pin_ptr == nullptr) {
#else
    if (posix_memalign(&host_pin_ptr, kMemAlignment, size) != 0) {
#endif
      MS_LOG(ERROR) << "Malloc host align memory failed.";
      return nullptr;
    }
  }
  return host_pin_ptr;
}

bool ReplaceWithPinTensorData(const BaseTensorPtr &tensor, size_t size) {
  const auto &input_tensor_data = tensor->data();
  if (input_tensor_data.is_pin_data()) {
    return true;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const auto soc_version = ms_context->ascend_soc_version();
  const auto is_ascend910_93 = soc_version == "ascend910_93";
  void *host_pin_ptr = AllocHostPinMemory(size, is_ascend910_93);
  if (host_pin_ptr == nullptr) {
    MS_LOG(WARNING) << "Alloc host pin memory failed.";
    return false;
  }
  // Copy original data to pinned memory if there is original data.
  if (tensor->data().const_data() != nullptr) {
    memcpy_s(host_pin_ptr, size, tensor->data_c(), size);
  } else if (tensor->device_address() != nullptr) {
    const auto device_address = std::dynamic_pointer_cast<device::DeviceAddress>(tensor->device_address());
    if (device_address != nullptr && device_address->GetDeviceType() == device::DeviceType::kCPU) {
      const auto src_ptr = tensor->device_address()->GetMutablePtr();
      if (src_ptr == nullptr) {
        MS_LOG(WARNING) << "CpuDeviceAddress has nullptr.";
        return false;
      }
      memcpy_s(host_pin_ptr, size, src_ptr, size);
      tensor->set_device_address(nullptr);
    }
  }
  // Create PinTensorData and set it to host tensor.
  tensor::TensorDataPtr pin_tensor_data = nullptr;
  if (is_ascend910_93) {
    pin_tensor_data = tensor::MakeTensorData<tensor::PinTensorData>(tensor->data_type(), tensor->shape(), host_pin_ptr, [](void *ptr) {
      device::ascend::AscendPinMemPool::GetInstance().FreeTensorMem(ptr);
    });
  } else {
    pin_tensor_data = tensor::MakeTensorData<tensor::PinTensorData>(tensor->data_type(), tensor->shape(), host_pin_ptr, [](void *ptr) {
      free(ptr);
    });
  }
  tensor->set_data(pin_tensor_data);
  return true;
}

bool RegisterHost(const DeviceContext *device_context, const BaseTensorPtr &tensor, size_t size, void **mapped_ptr) {
  void *host_ptr = tensor->data_c();
  if (host_ptr == nullptr) {
    MS_LOG(WARNING) << "The host ptr in tensor is nullptr";
    return false;
  }
  device_context->device_res_manager_->RegisterHost(host_ptr, size, mapped_ptr);
  if (*mapped_ptr == nullptr) {
    MS_LOG(WARNING) << "Mapped ptr after RegisterHost is nullptr.";
    return false;
  }
  return true;
}
}

tensor::BaseTensorPtr MoveToAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                                            const Int64ImmPtr &to, const BoolImmPtr &blocking) {
  OpRunner::InferOpOutput(op, input_tensor, to, blocking);
  auto stream_id = op->stream_id();
  auto device_context = op->device_context();
  auto to_value = GetValue<int64_t>(to);
  const auto &outputs = op->outputs();

  auto from = kCPU;
  auto input_addr = std::dynamic_pointer_cast<device::DeviceAddress>(input_tensor->device_address());
  if (input_addr != nullptr && input_addr->GetDeviceType() == device::DeviceType::kAscend) {
    from = kAscned;
  }

  auto output_tensor = outputs[0];
  MS_EXCEPTION_IF_NULL(output_tensor);
  if (from == to_value) {
    if (from == kAscned) {
      output_tensor->set_device_address(input_addr);
      MS_LOG(INFO) << "Move Ascend to Ascend, set DeviceAddress to output tensor.";
    }
    if (from == kCPU) {
      output_tensor->set_device_address(input_addr);
      output_tensor->set_data(input_tensor->data_ptr());
      MS_LOG(INFO) << "Move CPU to CPU, set DeviceAddress and TenosrData to output tensor.";
    }
    return output_tensor;
  }

  PyBoostUtils::PrepareOpOutputs(device_context, stream_id, outputs);
  auto output_addr = std::dynamic_pointer_cast<device::DeviceAddress>(output_tensor->device_address());
  MS_EXCEPTION_IF_NULL(output_addr);

  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  const auto size = LongToSize(input_tensor->data().nbytes());
  void *host_ptr = nullptr;
  BaseTensorPtr host_tensor = nullptr;
  if (from == kCPU) {
    if (!ReplaceWithPinTensorData(input_tensor, size)) {
      MS_LOG(EXCEPTION) << "Replace pin tensor data for input of MoveTo failed.";
    }
    // Create Input DeviceAddress
    PyBoostUtils::PrepareOpInputs(device_context, stream_id, input_tensor);
    input_addr = std::dynamic_pointer_cast<device::DeviceAddress>(input_tensor->device_address());
    MS_EXCEPTION_IF_NULL(input_addr);
    // No need to set device address for BaseTensor. It is used to store a mapped device ptr which registered to CANN.
    input_tensor->set_device_address(nullptr);
    // Register host pointer to device and record the mapped device pointer to the DeviceAddress.
    void *mapped_ptr = nullptr;
    if (!RegisterHost(device_context, input_tensor, size, &mapped_ptr)) {
      MS_LOG(EXCEPTION) << "Register host for input tensor failed.";
    }
    host_ptr = input_tensor->data_c();
    host_tensor = input_tensor;
    input_addr->set_ptr(mapped_ptr);

    PyBoostUtils::MallocOpOutputs(device_context, outputs);
  } else if (from == kAscned) {
    if (!ReplaceWithPinTensorData(output_tensor, size)) {
      MS_LOG(EXCEPTION) << "Replace pin tensor data for output of MoveTo failed.";
    }
    // No need to set device address for BaseTensor. It is used to store a mapped device ptr which registered to CANN.
    output_tensor->set_device_address(nullptr);
    void *mapped_ptr = nullptr;
    if (!RegisterHost(device_context, output_tensor, size, &mapped_ptr)) {
      MS_LOG(EXCEPTION) << "Register host for input tensor failed.";
    }
    host_ptr = output_tensor->data_c();
    host_tensor = output_tensor;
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
