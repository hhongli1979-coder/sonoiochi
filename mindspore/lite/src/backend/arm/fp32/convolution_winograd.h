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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_WINOGRAD_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_WINOGRAD_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "src/backend/arm/opclib/winograd_transform.h"
#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/base/convolution_base.h"
#include "src/backend/arm/base/matrix.h"

namespace mindspore::kernel {
class ConvolutionWinogradCPUKernel : public ConvolutionBaseCPUKernel {
 public:
  ConvolutionWinogradCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                               const std::vector<tensor::Tensor *> &outputs)
      : ConvolutionBaseCPUKernel(parameter, inputs, outputs){};
  ~ConvolutionWinogradCPUKernel() override {
    free(tmp_data_);
    free(insufficient_tmp_data_);
    free(trans_input_);
    free(gemm_out_);
    free(tmp_out_data_);
    delete trans_weight_;
    delete input_trans_func_param_;
    delete output_trans_func_param_;
  };
  int Init() override;
  int ReSize() override;
  int Run() override;
  void InitTmpBuffer();

 private:
  int kernel_unit_{};
  int input_unit_{};
  int output_unit_{};
  float *tmp_data_{};
  float *insufficient_tmp_data_{};
  float *trans_input_{};
  float *gemm_out_{};
  float *tmp_out_data_{};
  Matrix *trans_weight_{};
  InputTransFucParam *input_trans_func_param_;
  OutputTransFucParam *output_trans_func_param_;
  InputTransformUnitFunc input_trans_func_;
  OutputTransformUnitFunc output_trans_func_;
  TmpBufferAddress tmp_buffer_address_list_[5];
};
void WinogradFilterTransform(const float *weight_data, Matrix *trans_weight, int kernel_unit, int input_unit,
                             ConvParameter *conv_param);
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_CONVOLUTION_WINOGRAD_H_
