/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PY_CLASS_CREATE_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PY_CLASS_CREATE_GPU_KERNEL_H_

#include <memory>
#include <string>
#include <vector>
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/pyfunc/py_func_utils.h"
#include "backend/kernel_compiler/gpu/pyfunc/py_func_gpu_kernel.h"

namespace mindspore {
namespace kernel {
class PyInstanceRepository {
 public:
  int64_t insert(const py::object &object) {
    std::unique_lock<std::mutex> locker(mutex_);
    unique_id_++;
    py_object_map_.insert(std::make_pair(unique_id_, object));
    return unique_id_;
  }

  void erase(const int64_t handle) {
    std::unique_lock<std::mutex> locker(mutex_);
    py_object_map_.erase(handle);
  }

  py::object operator[](const int64_t handle) {
    const auto &iter = py_object_map_.find(handle);
    if (iter == py_object_map_.end()) {
      MS_LOG(EXCEPTION) << "Item never registered. handle: " << handle;
    }
    return iter->second;
  }

 private:
  int64_t unique_id_;
  std::map<int64_t, py::object> py_object_map_;
  std::mutex mutex_;
};

class PyClassCreateGpuKernel : public GpuKernel {
 public:
  PyClassCreateGpuKernel();
  ~PyClassCreateGpuKernel();

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; };
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; };
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; };
  bool Init(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

 protected:
  void InitSizeLists() override;

 private:
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;

  int64_t func_id_;
  py::function py_func_;
  bool init_;
  int64_t host_handle_;
  // Cache the handle to device use device-to-device copy instead of host-to-device copy for performance perpose.
  int64_t *device_handle_;
};

class PyClassMethodGpuKernel : public PyFuncGpuKernel {
 public:
  PyClassMethodGpuKernel() = default;
  ~PyClassMethodGpuKernel() = default;

  bool Init(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

 protected:
  void InitSizeLists() override;

 private:
  std::string method_name_;
  bool init_;
  int64_t handle_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PY_CLASS_CREATE_GPU_KERNEL_H_
