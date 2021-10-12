/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_TENSOR_ARRAY_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_TENSOR_ARRAY_H_

#include <vector>
#include <string>
#include <memory>
#include "backend/session/kernel_graph.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/kernel_compiler/kernel.h"
#include "runtime/device/gpu/gpu_memory_allocator.h"

namespace mindspore {
namespace device {
namespace gpu {

class TensorArray {
 public:
  TensorArray(const string &name, const TypePtr &dtype, std::vector<size_t> &shapes)
      : name_(name), dtype_(dtype), shapes_(shapes), valid_size_(0) {}
  const string name_;
  const TypePtr dtype_;
  const std::vector<size_t> shapes_;
  std::vector<mindspore::kernel::AddressPtr> tensors_;

  bool CheckValue(const TypeId &dtype, const std::vector<size_t> &shape) {
    MS_LOG(INFO) << "Check the data shape and type for tensor array.";
    if (dtype != dtype_->type_id()) {
      MS_LOG(ERROR) << "Invalid data type " << TypeIdLabel(dtype) << " for tensor array, the origin type is "
                    << TypeIdLabel(dtype_->type_id());
      return false;
    }
    if (shape != shapes_) {
      MS_LOG(ERROR) << "Invalid data shape " << shape << " for tensor array, the origin shape is " << shapes_;
      return false;
    }
    return true;
  }

  bool CheckReadIndexLogical(const int &index) {
    if (IntToSize(index) >= valid_size_) {
      MS_LOG(ERROR) << "Index " << index << " out of range " << valid_size_;
      return false;
    }
    return true;
  }

  // Add tensor to the TensorArray and increase the size.
  // Case 1: index > valid_size, Error.
  // Case 2: index == tensors_.size(), we need to increase both real tensors_ size and valid size, and add
  // the new dev_value to tensors_.
  // Case 3: index < tensors_size() and index > valid_size, we can reuse the memory in tensors_[index], so
  // only increase the valid_size.
  bool Write(int index, mindspore::kernel::AddressPtr dev_value) {
    MS_LOG(INFO) << "Write dev_value to tensorarray.";
    if (IntToSize(index) > valid_size_) {
      MS_LOG(ERROR) << "Index " << index << " out of range " << valid_size_;
      return false;
    } else if (IntToSize(index) == tensors_.size()) {
      MS_LOG(INFO) << "Write to index " << index << ", increase tensors' size to " << tensors_.size() + 1;
      tensors_.push_back(dev_value);
      valid_size_++;
    } else {
      MS_LOG(INFO) << "Reuse tensors in position " << index << ", tensors size is " << tensors_.size();
      valid_size_++;
    }
    return true;
  }

  // Function Read() can get the tensors in the scope of tensors_.
  mindspore::kernel::AddressPtr Read(const int &index) {
    if (IntToSize(index) >= tensors_.size()) {
      MS_LOG(EXCEPTION) << "Index " << index << " out of range " << tensors_.size();
    }
    MS_LOG(INFO) << "Read tensor index = " << index << ", addr = " << tensors_[index]->addr;
    return tensors_[index];
  }

  // FreeTensorArray() will free the memory in TensorArray.
  void FreeTensorArray() {
    MS_LOG(INFO) << "Free devive memory in TensorArray: " << name_;
    for (auto addr : tensors_) {
      if (addr != nullptr) {
        device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(static_cast<void *>(addr->addr));
      }
    }
  }

  // ClearTensorArray() will only set the valid size of TensorArray to zero. The memory in TensorArray is still
  // kept, In this situation， we can reuse the memory for next use.
  void ClearTensorArray() { valid_size_ = 0; }

  // A vector of tensor address are kept in a TensorArray. For memory reusing, we will keep the addr
  // after ClearTensorArray(), in this time, the valid size will be zero but the real size still kept as
  // tensors_.size(). Overall， using GetTensorArrayVlidSize() to get a logical TensorArray size, and using
  // GetTensorArrayRealSize() to get a physical TensorArray size.
  size_t GetTensorArrayValidSize() { return valid_size_; }
  size_t GetTensorArrayRealSize() { return tensors_.size(); }

 private:
  size_t valid_size_;
};
using TensorArray = TensorArray;
using TensorArrayPtr = std::shared_ptr<TensorArray>;
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_TENSOR_ARRAY_H_
