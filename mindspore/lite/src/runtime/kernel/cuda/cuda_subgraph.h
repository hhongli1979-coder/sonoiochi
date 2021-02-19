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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CUDA_KERNEL_CUDA_SUBGRAPH_KERNEL_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CUDA_KERNEL_CUDA_SUBGRAPH_KERNEL_H_

#include <set>
#include <vector>
#include <map>
#include "src/sub_graph_kernel.h"
#include "src/runtime/gpu/cuda/cuda_runtime.h"

namespace mindspore::kernel {
class CudaSubGraph : public SubGraphKernel {
 public:
  CudaSubGraph(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
               const std::vector<kernel::LiteKernel *> &inKernels, const std::vector<kernel::LiteKernel *> &outKernels,
               const std::vector<kernel::LiteKernel *> &nodes, const lite::InnerContext *ctx = nullptr)
      : SubGraphKernel(inputs, outputs, inKernels, outKernels, nodes, ctx) {
    cuda_runtime_ = cuda_runtime_wrap_.GetInstance();
    subgraph_type_ = kGpuSubGraph;
    this->name_ = "CudaSubGraph";
  }
  ~CudaSubGraph() override;

  int Prepare() override;
  int PreProcess() override;
  int PostProcess() override;
  int Init() override { return lite::RET_OK; }
  int ReSize() override;
  int Run() override;
  int Run(const KernelCallBack &before, const KernelCallBack &after) override { return this->Run(); }

 private:
  int InputTensorsTranslate();
  int OutputTensorsTranslate();
  void PrintData();

 private:
  std::map<lite::Tensor *, nvinfer1::ITensor *> ms_cuda_tensor_map_;
  GpuRuntimeWrapper<lite::cuda::CudaRuntime> cuda_runtime_wrap_;
  lite::cuda::CudaRuntime *cuda_runtime_{nullptr};
  nvinfer1::INetworkDefinition *cuda_network_{nullptr};
  nvinfer1::ICudaEngine *cuda_engine_{nullptr};
  nvinfer1::IExecutionContext *default_cuda_exec_conext_{nullptr};

  void **cuda_tensor_bindings_{nullptr};
  std::vector<lite::Tensor *> in_convert_tensors_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CUDA_KERNEL_CUDA_SUBGRAPH_KERNEL_H_
