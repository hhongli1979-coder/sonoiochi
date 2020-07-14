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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_3X3_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_3X3_H_

#include "src/lite_kernel.h"
#include "ir/anf.h"

#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/base/convolution_base.h"
#include "src/backend/arm/opclib/winograd_transform.h"

namespace mindspore::kernel {
class Convolution3x3CPUKernel : public ConvolutionBaseCPUKernel {
 public:
  Convolution3x3CPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                          const std::vector<tensor::Tensor *> &outputs)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs) {};
  ~Convolution3x3CPUKernel() override {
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
  float * ChooseInput();
  void InitTmpBuffer();
  static int CheckLayout(tensor::Tensor *input_tensor);

 private:
  int ic_remainder_{};
  float *nhwc4_input_ = nullptr;
  float *transformed_filter_addr_{};
  float *tile_buffer_{};
  float *block_unit_buffer_{};
  float *tmp_dst_buffer_{};
  float *tmp_out_{};
};
void ProcessFilter(float *origin_weight, float *dst_weight, ConvParameter *conv_param);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_3X3_H_
