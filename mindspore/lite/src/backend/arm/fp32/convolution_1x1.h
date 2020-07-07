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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_1X1_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_1X1_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/opclib/op_base.h"
#include "src/backend/arm/opclib/op_comm.h"
#include "src/backend/arm/opclib/winograd_transform.h"
#include "src/backend/arm/opclib/strassen_matmul.h"
#include "src/backend/arm/base/convolution_common.h"

namespace mindspore::kernel {
class Convolution1x1CPUKernel : public LiteKernel {
  explicit Convolution1x1CPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                                   const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
    conv_param_ = ((ConvParameter *)opParameter);
  };
  ~Convolution1x1CPUKernel() {
    delete matmul_param_;
    free(bias_ptr_);
    if (pre_trans_input_) {
      free(input_ptr_);
      //      free(output_ptr_);
    }
  };

  int Init() override;
  int Run() override;
  int InferShape() override;
  int ReSize() override;

 private:
  void InitConv1x1Param();
  void InitConv1x1Bias();
  void InitConv1x1MatmulParam();
  void Pre1x1Trans(float *src_input, float *src_output);

 private:
  int thread_count_;
  ConvParameter *conv_param_;
  StrassenMatMulParameter *matmul_param_;
  bool pre_trans_input_;
  float *bias_ptr_, *input_ptr_, *output_ptr_;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_1X1_H_
