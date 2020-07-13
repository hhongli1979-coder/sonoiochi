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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP16_CONVOLUTION_3x3_FP16_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP16_CONVOLUTION_3x3_FP16_H

#include <arm_neon.h>
#include "src/backend/arm/opclib/opclib.h"
#include "src/lite_kernel.h"
#include "ir/anf.h"

#include "src/backend/arm/opclib/winograd_transform.h"
#include "src/backend/arm/base/convolution_base.h"

namespace mindspore::kernel {
class Convolution3x3FP16CPUKernel : public ConvolutionBaseCPUKernel {
 public:
  Convolution3x3FP16CPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                              const std::vector<tensor::Tensor *> &outputs)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs) {};
  ~Convolution3x3FP16CPUKernel() override {
    free(transformed_filter_addr_);
    free(tile_buffer_);
    free(block_unit_buffer_);
    free(tmp_dst_buffer_);
    free(tmp_out_);
    if (nhwc4_input_ != nullptr) {
      free(nhwc4_input_);
    }
  };

  int Init() override;
  int ReSize() override;
  int Run() override;
  float16_t *ChooseInput();
  void InitTmpBuffer();
  int CheckLayout(tensor::Tensor *input_tensor);

 private:
  int ic_remainder_{};
  float16_t *nhwc4_input_ = nullptr;
  float16_t *transformed_filter_addr_{};
  float16_t *tile_buffer_{};
  float16_t *block_unit_buffer_{};
  float16_t *tmp_dst_buffer_{};
  float16_t *tmp_out_{};
};
void ProcessFilterFp16(float16_t *origin_weight, float16_t *dst_weight, ConvParameter *conv_param);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP16_CONVOLUTION_3x3_FP16_H
