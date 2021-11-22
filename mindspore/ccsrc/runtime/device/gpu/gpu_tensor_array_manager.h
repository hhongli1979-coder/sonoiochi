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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_TENSOR_ARRAY_MANAGER_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_TENSOR_ARRAY_MANAGER_H_

#include <vector>
#include <string>
#include <atomic>
#include "backend/session/kernel_graph.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "gpu_tensor_array.h"

namespace mindspore {
namespace device {
namespace gpu {
class TensorArrayMgr {
 public:
  ~TensorArrayMgr() = default;
  TensorArrayMgr() {}
  static TensorArrayMgr &GetInstance() noexcept {
    static TensorArrayMgr instance;
    return instance;
  }
  TensorArrayMgr(const TensorArrayMgr &) = delete;
  void AddTensorArrayToMap(int64_t handle, TensorArrayPtr ta) { tensors_map.emplace(std::make_pair(handle, ta)); }

  TensorArrayPtr GetTensorArrayByHandle(int64_t handle) {
    if (!tensors_map.count(handle)) {
      MS_LOG(EXCEPTION) << "Error handle [" << handle << "] to get tensorarray";
    } else {
      MS_LOG(INFO) << "Get TensorArray succeed, handle is " << handle;
      return tensors_map[handle];
    }
  }

  bool EraseTensorArrayFromMap(int64_t handle) {
    if (tensors_map.count(handle)) {
      MS_LOG(INFO) << "Erase tensorarray from map, handle number is " << handle;
      tensors_map.erase(handle);
      return true;
    } else {
      MS_LOG(ERROR) << "Erase failed, not such handle " << handle;
      return false;
    }
  }
  // Used as an unique handle number for each TensorArray.
  std::atomic<int64_t> tensor_array_handle_count = {0};

 private:
  // Store the TensorArrays in a map, as pair(handle, TensorArrayPtr).
  std::map<int64_t, TensorArrayPtr> tensors_map;
};
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_TENSOR_ARRAY_MANAGER_H_
