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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CUDA_KERNEL_POOLING_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CUDA_KERNEL_POOLING_H_

#include <vector>
#include <string>
#include <map>
#include "src/tensor.h"
#include "src/runtime/kernel/cuda/cuda_kernel.h"
#include "schema/model_generated.h"
#include "nnacl/pooling_parameter.h"
#include "schema/ops_generated.h"

namespace mindspore::kernel {

class PoolingCudaKernel : public CudaKernel {
 public:
  PoolingCudaKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                    const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx,
                    const mindspore::lite::PrimitiveC *primitive)
      : CudaKernel(parameter, inputs, outputs, ctx, primitive),
        param_(reinterpret_cast<PoolingParameter *>(parameter)) {}
  ~PoolingCudaKernel() override = default;
  int CheckSpecs() override;
  int Prepare() override;
  nvinfer1::ILayer *AddToQueue(nvinfer1::INetworkDefinition *network,
                               const std::map<lite::Tensor *, nvinfer1::ITensor *> &tensor_map) override;

 private:
  PoolingParameter *param_{nullptr};
};

}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_CUDA_KERNEL_POOLING_H_
