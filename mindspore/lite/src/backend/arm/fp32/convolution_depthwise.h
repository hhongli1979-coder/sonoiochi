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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_DEPTHWISE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_DEPTHWISE_H_

#include <vector>
#include "src/lite_kernel.h"
#include "src/backend/arm/base/convolution_common.h"

namespace mindspore::kernel {
class ConvolutionDepthwiseCPUKernel : public LiteKernel {
 public:
  explicit ConvolutionDepthwiseCPUKernel(schema::Primitive *primitive, const std::vector<tensor::Tensor *> &inputs,
                                         const std::vector<tensor::Tensor *> &outputs)
<<<<<<< HEAD
      : LiteKernel(parameter, inputs, outputs) {
//    conv_param_ = (ConvParameter *)parameter;
  };
  ~ConvolutionDepthwiseCPUKernel() override { delete conv_param_; };
  void InitKernel(const CNodePtr &kernel_node);
  int Init() override;
=======
      : LiteKernel(primitive, inputs, outputs) {
//    conv_param_ = (ConvParameter *)parameter;
  };
  ~ConvolutionDepthwiseCPUKernel() override { delete conv_param_; };
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx);
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  int Init();

 private:
  ConvParameter *conv_param_{};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_DEPTHWISE_H_
