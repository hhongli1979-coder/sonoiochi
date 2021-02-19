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

#ifndef MINDSPORE_LITE_SRC_CUDA_PLUGIN_KERNEL_H_
#define MINDSPORE_LITE_SRC_CUDA_PLUGIN_KERNEL_H_

#include <vector>
#include <set>
#include <map>
#include <string>
#include "NvInfer.h"
#include "src/lite_kernel.h"
#include "include/errorcode.h"
#include "src/runtime/kernel/cuda/cuda_kernel.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
class CudaPluginKernel : public CudaKernel, public nvinfer1::IPluginV2DynamicExt {
 public:
  CudaPluginKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                   const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx,
                   const mindspore::lite::PrimitiveC *primitive)
      : CudaKernel(parameter, inputs, outputs, ctx, primitive) {}
  ~CudaPluginKernel() override;
  int Prepare() override { return RET_ERROR; }
  nvinfer1::ILayer *AddToQueue(nvinfer1::INetworkDefinition *network,
                               const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) override;
  int Run() override { return RET_OK; }
  int InitWeights() override { return RET_OK; }
  int CheckSpecs() override { return RET_OK; }
  int enqueue(const nvinfer1::PluginTensorDesc *inputDesc, const nvinfer1::PluginTensorDesc *outputDesc,
              const void *const *inputs, void *const *outputs, void *workspace, cudaStream_t stream) override {
    return -1;
  }
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_CUDA_PLUGIN_KERNEL_H_
