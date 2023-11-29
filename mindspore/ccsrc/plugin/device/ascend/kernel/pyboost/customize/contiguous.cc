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

#include "plugin/device/ascend/kernel/pyboost/customize/contiguous.h"
#include "kernel/pyboost/op_register.h"
#include "kernel/pyboost/py_boost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr ContiguousAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor) {
  MS_LOG(DEBUG) << "Call start";
  MS_EXCEPTION_IF_NULL(input_tensor);

  auto old_storage_info = input_tensor->storage_info();
  if (old_storage_info == nullptr || old_storage_info->is_contiguous) {
    // tensor is contiguous, no need contiguous
    op->EmplaceOutput(input_tensor);
    op->SetOutputAbs(input_tensor->ToAbstract());
    return input_tensor;
  }

  auto old_device_address = std::dynamic_pointer_cast<device::DeviceAddress>(input_tensor->device_address());
  MS_EXCEPTION_IF_NULL(old_device_address);
  std::vector<tensor::TensorPtr> outputs;
  std::vector<pynative::DeviceAddressPromisePtr> device_sync_promises;
  PyBoostUtils::CreateOutputTensor(input_tensor->ToAbstract(), &outputs, &device_sync_promises);
  op->SetOutput(outputs);
  op->SetDeviceSyncPromises(std::move(device_sync_promises));
  op->SetOutputAbs(op->output(0)->ToAbstract());

  // Async
  DispatchRun(std::make_shared<pynative::PyBoostDeviceTask>([op, old_device_address, old_storage_info]() {
    auto new_device_address = PyBoostUtils::ContiguousByDeviceAddress(old_device_address, old_storage_info);
    if (op->device_sync_promises().empty()) {
      MS_LOG(EXCEPTION) << "device_sync_promises_ is empty";
    }
    op->device_sync_promises()[0]->SetValue(
      std::make_shared<pynative::DeviceAddressFutureData>(new_device_address, nullptr));
  }));
  MS_LOG(DEBUG) << "Call end";
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
