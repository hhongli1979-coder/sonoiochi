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

#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/opclib/op_base.h"
#include "src/backend/arm/opclib/op_comm.h"
#include "src/backend/arm/opclib/winograd_transform.h"
#include "src/backend/arm/opclib/strassen_matmul.h"
#include "src/backend/arm/base/convolution_base.h"
#include "src/backend/arm/base/layout_transform.h"

namespace mindspore::kernel {
class Convolution1x1CPUKernel : public ConvolutionBaseCPUKernel {
 public:
  Convolution1x1CPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                          const std::vector<tensor::Tensor *> &outputs)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs) {
    thread_count_ = 2; /* todo  get thread_count_ by input */
  };
  ~Convolution1x1CPUKernel();
  int Init() override;
  int Run() override;
  int ReSize() override;

 public:
  int DoStrassen(int task_id);
  int DoPostFunc(int task_id);

 private:
  int InitConv1x1Param();
  int InitConv1x1BiasWeight();
  void InitConv1x1MatmulParam();
  void Pre1x1Trans(float *src_input, float *src_output);
  void InitInputBuf(float *src_in, float **c4_buf);

 private:
  StrassenMatMulParameter *matmul_param_;
  bool pre_trans_input_;
  bool input_c4_;
  int thread_count_;
  int thread_hw_count_;
  int thread_hw_stride_;
  int thread_oc4_count_;
  int thread_oc4_stride_;
  float *bias_ptr_;
  float *weight_ptr_;
  float *in_c4_buf_;
  float *tmp_ptr_;
  float *input_ptr_;
  float *output_ptr_;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_1X1_H_
