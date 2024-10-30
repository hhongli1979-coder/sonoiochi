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

  dvm::DType TransType(TypeId type) {
    switch (type) {
      case kNumberTypeBool:
        return dvm::DType::kBool;
      case kNumberTypeInt32:
        return dvm::DType::kInt32;
      case kNumberTypeFloat16:
        return dvm::DType::kFloat16;
      case kNumberTypeFloat32:
        return dvm::DType::kFloat32;
      case kNumberTypeBFloat16:
        return dvm::DType::kBFloat16;
      default:
        return dvm::DType::kTypeEnd;
    }
  }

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

  void *AllocWorkspace(uint64_t size) {
    auto &store = outputs_.emplace_back();
    store.op = nullptr;
    store.dev_addr = std::make_shared<device::ascend::AscendDeviceAddress>(nullptr, size);
    device_context_->device_res_manager_->AllocateMemory(store.dev_addr.get(), stream_id_);
    return store.dev_addr->GetMutablePtr();
  }

  dvm::Kernel kernel_;
  const DeviceContext *device_context_{nullptr};
  size_t stream_id_{0};

 private:
  void Clear() {
    for (size_t i = 0; i < input_used_; i++) {
      inputs_[i]->tensor.reset();
    }
    ops_map_.clear();
    input_used_ = 0;
    outputs_.clear();
    reloc_entry_.clear();
    device_context_ = nullptr;
    kernel_.EagerClear();
    DvmKernelManager::Instance().FreeKernel(this);
  }

  struct Load {
    Load() = default;
    dvm::ShapeRef shape;
    dvm::NDObject *op;
    BaseTensorPtr tensor;
  };

  struct Store {
    Store() = default;
    Store(dvm::NDObject *p, const BaseTensorPtr &t) : op(p) {
      dev_addr = std::static_pointer_cast<device::DeviceAddress>(t->device_address());
      MS_EXCEPTION_IF_NULL(dev_addr);
    }
    dvm::NDObject *op;
    device::DeviceAddressPtr dev_addr;
  };

  std::unordered_map<void *, dvm::NDObject *> ops_map_;
  std::vector<Load *> inputs_;
  std::vector<Store> outputs_;
  std::vector<dvm::RelocEntry> reloc_entry_;
  std::vector<std::pair<uint32_t, void *>> cross_stream_addrs_;
  size_t input_used_{0};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_DVM_KERNEL_H_
