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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_DVM_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_DVM_KERNEL_H_

#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include <queue>
#include <mutex>
#include "plugin/device/ascend/hal/device/ascend_device_address.h"
#include "plugin/device/ascend/kernel/dvm/dvm.h"
#include "mindspore/core/include/ir/base_tensor.h"
#include "kernel/common/pyboost/op_runner.h"
#include "runtime/pynative/dvm_kernel.h"

namespace mindspore {
namespace kernel {
using ShapeRefPtr = std::shared_ptr<dvm::ShapeRef>;
using BaseTensorPtr = tensor::BaseTensorPtr;
using OpRunnerPtr = std::shared_ptr<pyboost::OpRunner>;
using AscendDeviceAddressPtr = std::shared_ptr<device::ascend::AscendDeviceAddress>;

class DvmKernelAscend : public DvmKernel {
 public:
  DvmKernelAscend();
  ~DvmKernelAscend();
  void Flush() override;
  dvm::NDObject *Input(const BaseTensorPtr &x);
  void Output(const BaseTensorPtr &tensor, dvm::NDObject *obj);

  ShapeVector GetShape(dvm::NDObject *obj) {
    auto shape_ref = kernel_.GetShape(obj);
    return ShapeVector(shape_ref->data, shape_ref->data + shape_ref->size);
  }

  dvm::DType TransType(TypeId type) { return types_map_[type]; }

  bool SetContextAndStream(const DeviceContext *device_context, size_t stream_id) {
    if (device_context_ == nullptr) {
      // first invocation
      device_context_ = device_context;
      stream_id_ = stream_id;
      return true;
    }
    // other invocations need check if device_context changed or stream_id changed
    return stream_id_ == stream_id && device_context_ == device_context;
  }

  dvm::Kernel kernel_;
  const DeviceContext *device_context_{nullptr};
  size_t stream_id_{0};
  std::vector<AscendDeviceAddressPtr> workspace_;

 private:
  void Clear() {
    ops_map_.clear();
    input_used_ = 0;
    inputs_tensor_.clear();
    outputs_.clear();
    outputs_tensor_.clear();
    reloc_entry_.clear();
    workspace_.clear();
    device_context_ = nullptr;
  }

  struct Load {
    Load() = default;
    dvm::ShapeRef shape;
    dvm::NDObject *op;
  };

  std::unordered_map<void *, dvm::NDObject *> ops_map_;
  std::vector<Load *> inputs_;
  std::vector<BaseTensorPtr> inputs_tensor_;
  std::vector<dvm::NDObject *> outputs_;
  std::vector<BaseTensorPtr> outputs_tensor_;
  std::vector<dvm::RelocEntry> reloc_entry_;
  size_t input_used_{0};
  static std::unordered_map<TypeId, dvm::DType> types_map_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_DVM_KERNEL_H_
