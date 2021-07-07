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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_KERNEL_H_

#include <memory>
#include <string>
#include <vector>
#include <Python.h>
#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "pipeline/jit/parse/python_adapter.h"

namespace mindspore {
namespace kernel {
class PyFuncKernel : public GpuKernel {
 public:
  PyFuncKernel() : init_(false) {}
  ~PyFuncKernel() = default;

  const std::vector<size_t> &GetInputSizeList() const override;
  const std::vector<size_t> &GetOutputSizeList() const override;
  const std::vector<size_t> &GetWorkspaceSizeList() const override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  bool Init(const CNodePtr &kernel_node) override;

 protected:
  void InitSizeLists() override;

 private:
  void ParsePyFunc();
  size_t SizeInByte(const std::vector<int64_t> &shape, const TypePtr &type);
  void ArrayToRawMem(const py::array &array, const AddressPtr &address, cudaStream_t stream);
  py::tuple RawMemToArray(const std::vector<AddressPtr> &inputs, cudaStream_t stream);
  size_t func_id_;
  py::function py_func_;

  bool init_;
  std::vector<std::vector<int64_t>> in_shapes_;
  std::vector<TypePtr> in_types_;
  std::vector<std::vector<int64_t>> out_shapes_;
  std::vector<TypePtr> out_types_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;

  // The kernel hold the input tensors during execution to avoid dynamic malloc/free host memory.
  // Using pinned host memory to accelarate transfer speed.
  std::vector<std::shared_ptr<tensor::Tensor>> input_tensors_;
};

MS_REG_GPU_KERNEL(PyFunc, PyFuncKernel)
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_KERNEL_H_
