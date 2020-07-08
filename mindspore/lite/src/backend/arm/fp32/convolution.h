/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_H_

#include "src/lite_kernel.h"
#include "session/anf_runtime_algorithm.h"
#include "src/ops/ops.h"
#include "src/backend/arm/opclib/opclib.h"

namespace mindspore::kernel {
class ConvolutionCPUKernel : public LiteKernel {
 public:
  explicit ConvolutionCPUKernel(const lite::Primitive *primitive, const std::vector<tensor::Tensor *> &inputs,
                                const std::vector<tensor::Tensor *> &outputs)
<<<<<<< HEAD
      : LiteKernel(parameter, inputs, outputs) {};
  ~ConvolutionCPUKernel() override { delete packed_weight_; };

  int Init();
=======
      : LiteKernel(primitive, inputs, outputs){
          Init(primitive);
        };
  ~ConvolutionCPUKernel() override { delete packed_weight_; };

>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  int InferShape();
  int ReSize() override;
  int Run() override;

 private:
  void Init(const lite::Primitive *primitive);

 private:
  ConvParameter *conv_param_;
  Packed *packed_weight_{};
  // todo delete later
  float *weight_data{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_H_
