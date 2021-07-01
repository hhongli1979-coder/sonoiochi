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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_CONVOLUTION_1X1_FP16_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_CONVOLUTION_1X1_FP16_H_

#include <arm_neon.h>
#include <vector>
#include "src/inner_kernel.h"
#include "src/runtime/kernel/arm/base/convolution_base.h"
#include "src/common/utils.h"
#include "nnacl/matmul_parameter.h"
#include "nnacl/fp16/matmul_fp16.h"

namespace mindspore::kernel {
using RowMajor2ColMajorFun = void (*)(const float16_t *src_ptr, float16_t *dst_ptr, size_t src_stride,
                                      size_t dst_stride);
using MatMulRowxColFun void (*)(const float16_t *a, const float16_t *b, float16_t *dst, const float16_t *bias,
                                ActType act_type, int deep, int row, int col, size_t stride);
class Convolution1x1FP16CPUKernel : public ConvolutionBaseCPUKernel {
 public:
  Convolution1x1FP16CPUKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                              const std::vector<lite::Tensor *> &outputs, const InnerContext *ctx, void *origin_weight,
                              void *origin_bias)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs, ctx),
        origin_weight_(origin_weight),
        origin_bias_(origin_bias) {}
  ~Convolution1x1FP16CPUKernel() override;

  int Init() override;
  int ReSize() override;
  int Run() override;
  int Eval() override;

 public:
  int RunOc(int task_id);
  int RunHw(int task_id);

 private:
  void FreeTmpBuffer();
  void FreeRunBuffer();
  int InitConv1x1Param();
  int InitMatmulParam();
  int InitWeightBias();
  void RowMajor2ColMajor(float16_t *origin_input, float16_t *input, int row, int col);
  int RunMatMul(float16_t *input, float16_t *weight_ptr, float16_t *output, float16_t *bias, int row, int col);

 private:
  bool pre_trans_input_ = false;
  bool multi_thread_by_hw_ = false;
  int thread_count_ = 1;
  int thread_stride_ = 0;
  void *origin_weight_;  // do not free
  void *origin_bias_;    // do not free
  float16_t *weight_ptr_ = nullptr;
  float16_t *input_ptr_ = nullptr;
  float16_t *pack_input_ = nullptr;
  float16_t *output_ptr_ = nullptr;
  MatMulParameter *matmul_param_ = nullptr;
  int col_tile_;
  int row_tile_;
#ifdef ENABLE_ARM64
  int oc_res_ = 0;
#endif
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_FP16_CONVOLUTION_1X1_FP16_H_
