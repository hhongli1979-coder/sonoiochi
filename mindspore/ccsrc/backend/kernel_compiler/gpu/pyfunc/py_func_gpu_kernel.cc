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
#include "backend/kernel_compiler/gpu/pyfunc/py_func_gpu_kernel.h"

#include <memory>
#include <vector>
#include "abstract/utils.h"
#include "runtime/device/gpu/gpu_device_address.h"

namespace mindspore {
namespace kernel {
bool PyFuncGpuKernel::Init(const CNodePtr &kernel_node) {
  func_id_ = AnfAlgo::GetNodeAttr<int64_t>(kernel_node, "fn_id");
  InitKernel(kernel_node);

  // Register host pinned memory for performance.
  for (size_t i = 0; i < input_infos_.shapes.size(); i++) {
    auto &tensor = input_tensors_[i];
    cudaHostRegister(tensor->data_c(), tensor->Size(), cudaHostRegisterDefault);
  }

  InitSizeLists();
  return true;
}

bool PyFuncGpuKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                             const std::vector<AddressPtr> &outputs, void *stream) {
  stream_ = reinterpret_cast<cudaStream_t>(stream);
  py::gil_scoped_acquire gil_acquire;
  // Parse Python function in `GpuKernel::Launch` instead of `GpuKernel::Init`.
  // The `GpuKernel::Init` running in different context depends on the execution mode:
  //   Graph Mode + nn.Cell: hold the GIL as `Executor::CompileGraph` marking `long_run` true.
  //   PyNative Mode: Invoke by `Executor::RunOp` which release GIL.
  //   Graph Mode + Primitive: Invoke by `Executor::RunOp` but MsContext shows Graph_Mode.
  if (!init_) {
    py_func_ = PyFuncUtils::GetPythonFunc(func_id_);
    init_ = true;
  }

  return Execute(inputs, outputs);
}

void PyFuncGpuKernel::InitSizeLists() {
  for (size_t i = 0; i < input_infos_.shapes.size(); i++) {
    input_size_list_.push_back(PyFuncUtils::SizeInByte(input_infos_.shapes[i], input_infos_.dtypes[i]));
  }

  for (size_t j = 0; j < output_infos_.shapes.size(); j++) {
    output_size_list_.push_back(PyFuncUtils::SizeInByte(output_infos_.shapes[j], output_infos_.dtypes[j]));
  }

  // Add an extra placeholder when output is none.
  if (output_size_list_.empty()) {
    output_size_list_.push_back(sizeof(int32_t));
  }
}

void PyFuncGpuKernel::CopyToHost(void *dst, void *src, size_t size) {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, stream_),
                                     "cudaMemcpyAsync failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(stream_), "cudaStreamSynchronize failed");
}

void PyFuncGpuKernel::CopyToDevice(void *dst, void *src, size_t size) {
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream_),
                                     "cudaMemcpyAsync failed.");
  CHECK_CUDA_RET_WITH_EXCEPT_NOTRACE(cudaStreamSynchronize(stream_), "cudaStreamSynchronize failed");
}

MS_REG_GPU_KERNEL(PyFunc, PyFuncGpuKernel)
}  // namespace kernel
}  // namespace mindspore
