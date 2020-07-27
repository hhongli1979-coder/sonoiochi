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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_INT8_CONVOLUTION_INT8_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_INT8_CONVOLUTION_INT8_H_

#include <vector>
#include "src/lite_kernel.h"

#include "src/runtime/kernel/arm/base/convolution_base.h"
#include "src/runtime/kernel/arm/opclib/optimized_kernel.h"

namespace mindspore::kernel {
typedef void (*GEMM_FUNC)(uint8_t *dst, const int8_t *src, const int8_t *weight, const int32_t *bias, size_t ksize,
                          size_t ic4, size_t output_channel, size_t offset, const int32_t *input_sum, size_t act_min,
                          size_t act_max, size_t out_zp, size_t out_multiplier, size_t shift_before,
                          size_t shift_after);

class ConvolutionInt8CPUKernel : public ConvolutionBaseCPUKernel {
 public:
  ConvolutionInt8CPUKernel(OpParameter *parameter, const std::vector<lite::tensor::Tensor *> &inputs,
                           const std::vector<lite::tensor::Tensor *> &outputs, const Context *ctx)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs, ctx) {}
  ~ConvolutionInt8CPUKernel() override {
    if (packed_weight_ != nullptr) {
      free(packed_weight_);
    }
    if (packed_input_ != nullptr) {
      free(packed_input_);
    }
    if (input_sum_ != nullptr) {
      free(input_sum_);
    }
    if (tmp_dst_ != nullptr) {
      free(tmp_dst_);
    }
    if (tmp_out_ != nullptr) {
      free(tmp_out_);
    }
    FreeQuantParam();
  };

  int Init() override;
  int ReSize() override;
  int Run() override;
  int RunImpl(int task_id);
  void CheckSupportOptimize();
  int InitOpt();
  int InitWeightBiasOpt();
  int InitTmpBufferOpt();
  int InitWeightBias();
  int InitTmpBuffer();
  void ConfigInputOutput();

 private:
  bool support_optimize_ = true;
  int8_t *packed_weight_ = nullptr;
  int8_t *packed_input_ = nullptr;
  int32_t *input_sum_ = nullptr;
  int32_t *tmp_dst_ = nullptr;
  uint8_t *tmp_out_ = nullptr;
  GEMM_FUNC gemm_func_ = nullptr;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_INT8_CONVOLUTION_INT8_H_

