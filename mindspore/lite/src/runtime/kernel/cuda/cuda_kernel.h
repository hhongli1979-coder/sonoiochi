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

#ifndef MINDSPORE_LITE_SRC_CUDA_KERNEL_H_
#define MINDSPORE_LITE_SRC_CUDA_KERNEL_H_

#include <vector>
#include <set>
#include <map>
#include <string>
#include "NvInfer.h"
#include "src/lite_kernel.h"
#include "include/errorcode.h"
#include "src/runtime/gpu/cuda/cuda_runtime.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
class CudaKernel : public LiteKernel {
 public:
  CudaKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
             const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx,
             const mindspore::lite::PrimitiveC *primitive)
      : LiteKernel(parameter, inputs, outputs, ctx, primitive) {
    cuda_runtime_ = cuda_runtime_wrap_.GetInstance();
  }
  ~CudaKernel() override;
  int Prepare() override { return RET_ERROR; }
  virtual nvinfer1::ILayer *AddToQueue(nvinfer1::INetworkDefinition *network,
                                       const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) {
    return nullptr;
  }
  int Run() override { return RET_OK; }
  int ReleaseWeight();
  void SetLayerName();
  virtual int InitWeights() { return RET_OK; }
  virtual int CheckSpecs() { return RET_OK; }

 protected:
  nvinfer1::ILayer *output_layer_;
  std::vector<nvinfer1::ILayer *> layers_;
  std::vector<nvinfer1::Weights *> weights_;
  lite::cuda::CudaRuntime *cuda_runtime_;
  GpuRuntimeWrapper<lite::cuda::CudaRuntime> cuda_runtime_wrap_;
};

template <class T>
kernel::LiteKernel *CudaKernelCreator(const std::vector<lite::Tensor *> &inputs,
                                      const std::vector<lite::Tensor *> &outputs, OpParameter *opParameter,
                                      const lite::InnerContext *ctx, const kernel::KernelKey &desc,
                                      const mindspore::lite::PrimitiveC *primitive) {
  auto *kernel = new (std::nothrow) T(reinterpret_cast<OpParameter *>(opParameter), inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel " << opParameter->name_ << "is nullptr.";
    free(opParameter);
    return nullptr;
  }
  auto ret = kernel->CheckSpecs();
  if (ret != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "Check " << opParameter->name_ << " specification failed!";
    delete kernel;
    return nullptr;
  }
  return kernel;
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_CUDA_KERNEL_H_
