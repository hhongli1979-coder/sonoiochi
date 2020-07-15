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

#ifndef MINDSPORE_LITE_SRC_BACKEND_OPENCL_MATMUL_H_
#define MINDSPORE_LITE_SRC_BACKEND_OPENCL_MATMUL_H_

#include <vector>
#include "ir/anf.h"
#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/conv_parameter.h"
#include "src/runtime/opencl/opencl_runtime.h"

namespace mindspore::kernel {

class MatMulOpenCLKernel : public LiteKernel {
 public:
  explicit MatMulOpenCLKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                              const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
    parameter_ = (ConvParameter *)parameter;
  };
  ~MatMulOpenCLKernel() override{};
  void InitKernel(const CNodePtr &kernel_node);

  int Init() override;
  int InferShape(){};
  int ReSize() override;
  int Run() override;
  void PadWeight(const float *weight, float *padWeight, const int ci, const int co);

  private : ConvParameter *parameter_;
  cl::Kernel kernel_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_OPENCL_DEPTHWISE_H_
