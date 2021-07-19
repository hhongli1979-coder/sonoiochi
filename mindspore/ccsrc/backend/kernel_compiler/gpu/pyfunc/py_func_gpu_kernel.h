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
#include "backend/kernel_compiler/gpu/gpu_kernel.h"
#include "backend/kernel_compiler/gpu/gpu_kernel_factory.h"
#include "backend/kernel_compiler/gpu/pyfunc/py_func_base.h"

namespace mindspore {
namespace kernel {
class PyFuncGpuKernel : public GpuKernel, public PyFuncBase {
 public:
  PyFuncGpuKernel() : stream_(nullptr) {}
  ~PyFuncGpuKernel() = default;

  const std::vector<size_t> &GetInputSizeList() const override { return input_size_list_; };
  const std::vector<size_t> &GetOutputSizeList() const override { return output_size_list_; };
  const std::vector<size_t> &GetWorkspaceSizeList() const override { return workspace_size_list_; };
  bool Init(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

 protected:
  void InitSizeLists() override;
  cudaStream_t stream_;
  void CopyToHost(void *dst, void *src, size_t size) override;
  void CopyToDevice(void *dst, void *src, size_t size) override;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_PYFUNC_KERNEL_H_
