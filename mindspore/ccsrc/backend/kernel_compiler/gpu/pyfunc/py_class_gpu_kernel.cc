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
#include "backend/kernel_compiler/gpu/pyfunc/py_class_gpu_kernel.h"

#include <memory>
#include <string>
#include <vector>
#include "runtime/device/gpu/gpu_device_address.h"
#include "backend/kernel_compiler/gpu/pyfunc/py_func_utils.h"
#include "runtime/device/gpu/gpu_memory_manager.h"
#include "runtime/device/gpu/gpu_memory_manager.h"
#include "utils/singleton.h"

namespace mindspore {
namespace kernel {
PyClassCreateGpuKernel::PyClassCreateGpuKernel() {
  device_handle_ =
    static_cast<int64_t *>(device::gpu::GPUMemoryAllocator::GetInstance().AllocTensorMem(sizeof(int64_t)));
}

PyClassCreateGpuKernel::~PyClassCreateGpuKernel() {
  auto &repository = Singleton<PyInstanceRepository>::Instance();
  repository.erase(host_handle_);
  device::gpu::GPUMemoryAllocator::GetInstance().FreeTensorMem(static_cast<void *>(device_handle_));
};

bool PyClassCreateGpuKernel::Init(const CNodePtr &kernel_node) {
  func_id_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "class_id");
  InitSizeLists();
  return true;
}

bool PyClassCreateGpuKernel::Launch(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                    const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (!init_) {
    if (Py_IsInitialized() != true) {
      MS_LOG(ERROR) << "Py_IsInitialized failed.";
      return false;
    }

    // The data preprocessing and data computation constitute a pipeline.
    // As the kernel may dispatch to device before data ready,
    // it may lead to dead lock if the data preprocessing threads acquire gil too.
    // So synchronize stream before acquiring gil could break circular dependence.
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(stream), "cudaStreamSynchronize failed");

    py::gil_scoped_acquire gil_acquire;
    py_func_ = PyFuncUtils::GetPythonFunc(func_id_);
    const py::object &instance = py_func_();
    auto &repository = Singleton<PyInstanceRepository>::Instance();
    host_handle_ = repository.insert(instance);

    // Cache the handle to device to using device-to-device copy next iterator.
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(device_handle_, &host_handle_, sizeof(int64_t), cudaMemcpyHostToDevice, stream),
      "cudaMemcpyAsync failed.");
    init_ = true;
  }

  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
    cudaMemcpyAsync(outputs[0]->addr, device_handle_, sizeof(int64_t), cudaMemcpyDeviceToDevice, stream),
    "cudaMemcpyAsync failed.");
  return true;
}

void PyClassCreateGpuKernel::InitSizeLists() { output_size_list_.push_back(sizeof(int64_t)); }

bool PyClassMethodGpuKernel::Init(const CNodePtr &kernel_node) {
  method_name_ = AnfAlgo::GetNodeAttr<std::string>(kernel_node, "method_name");
  InitKernel(kernel_node);

  // Register host pinned memory for performance.
  for (size_t i = 0; i < input_infos_.shapes.size(); i++) {
    auto &tensor = input_tensors_[i];
    cudaHostRegister(tensor->data_c(), tensor->Size(), cudaHostRegisterDefault);
  }

  InitSizeLists();
  return true;
}

bool PyClassMethodGpuKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                    const std::vector<AddressPtr> &outputs, void *stream) {
  if (Py_IsInitialized() != true) {
    MS_LOG(ERROR) << "Py_IsInitialized failed.";
    return false;
  }
  py::gil_scoped_acquire gil_acquire;
  stream_ = reinterpret_cast<cudaStream_t>(stream);

  if (!init_) {
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(
      cudaMemcpyAsync(&handle_, inputs[0]->addr, sizeof(int64_t), cudaMemcpyDeviceToHost, stream_),
      "cudaMemcpyAsync failed.");
    CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(stream_), "cudaStreamSynchronize failed");

    auto &repository = Singleton<PyInstanceRepository>::Instance();
    const py::object &class_instance = repository[handle_];
    const py::object &method = class_instance.attr(method_name_.c_str());
    py_func_ = method.cast<py::function>();
    init_ = true;
  }
  std::vector<AddressPtr> args;
  std::copy(inputs.begin() + 1, inputs.end(), std::back_inserter(args));
  return Execute(args, outputs);
}

void PyClassMethodGpuKernel::InitSizeLists() {
  // For class instance handle.
  input_size_list_.push_back(sizeof(int64_t));

  // For method arguments.
  for (size_t i = 0; i < input_infos_.shapes.size(); i++) {
    input_size_list_.push_back(PyFuncUtils::SizeInByte(input_infos_.shapes[i], input_infos_.dtypes[i]));
  }

  // For method outputs
  for (size_t j = 0; j < output_infos_.shapes.size(); j++) {
    output_size_list_.push_back(PyFuncUtils::SizeInByte(output_infos_.shapes[j], output_infos_.dtypes[j]));
  }

  // Add an extra placeholder when output is none.
  if (output_size_list_.empty()) {
    output_size_list_.push_back(sizeof(int32_t));
  }
}

MS_REG_GPU_KERNEL(PyClassCreate, PyClassCreateGpuKernel)
MS_REG_GPU_KERNEL(PyClassMethod, PyClassMethodGpuKernel)
}  // namespace kernel
}  // namespace mindspore
