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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_UINT8_CONVOLUTION_INT8_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_UINT8_CONVOLUTION_INT8_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/base/convolution_base.h"

namespace mindspore::kernel {
class ConvolutionInt8CPUKernel : public ConvolutionBaseCPUKernel {
 public:
  ConvolutionInt8CPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                            const std::vector<tensor::Tensor *> &outputs)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs) {};
  ~ConvolutionInt8CPUKernel() override {
    delete conv_param_;
    free(packed_weight_);
    free(packed_input_);
    free(input_sum_);
    free(tmp_dst_);
    free(tmp_out_);
  };

  int Init() override;
  int ReSize() override;
  int Run() override;
  void InitTmpBuffer();

 private:
  ConvParameter *conv_param_{};
  int8_t *packed_weight_;
  int8_t *packed_input_;
  int32_t *input_sum_;
  int32_t *tmp_dst_;
  uint8_t *tmp_out_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_UINT8_CONVOLUTION_INT8_H_
