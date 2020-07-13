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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONVOLUTION_BASE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONVOLUTION_BASE_H_

#include <vector>
#include <string>
#include <limits>
#include <unistd.h>
#ifdef ENABLE_ARM
#include <arm_neon.h>
#include <android/log.h>
#endif
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "src/backend/arm/opclib/conv.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/base/layout_transform.h"

#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define BLOCK 4

using mindspore::schema::PadMode;
using mindspore::schema::QuantType;

namespace mindspore::kernel {
namespace {
constexpr int kInputIndex = 0;
constexpr int kWeightIndex = 1;
constexpr int kBiasIndex = 2;
constexpr int kOutputIndex = 0;
constexpr int kNHWC_N = 0;
constexpr int kNHWC_H = 1;
constexpr int kNHWC_W = 2;
constexpr int kNHWC_C = 3;
constexpr int kInputSize1 = 2;
constexpr int kInputSize2 = 3;
}  // namespace

class ConvolutionBaseCPUKernel : public LiteKernel {
 public:
  ConvolutionBaseCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                           const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
    conv_param_ = ((ConvParameter *)opParameter);
  };
  ~ConvolutionBaseCPUKernel() override {
    if (bias_data_ != nullptr) {
      free(bias_data_);
    }
    if (nhwc4_input_ != nullptr) {
      free(nhwc4_input_);
    }
  };

  int Init() override;
  int InferShape();
  int ReSize() override { return 0; };
  int Run() override { return 0; };
  virtual int CheckLayout(tensor::Tensor *input_tensor);

 protected:
  int thread_count_{};
  void *bias_data_{};
  void *nhwc4_input_{};
  ConvParameter *conv_param_;
  LayoutConvertor convert_func_{};
};
void InitConvParam(ConvParameter *conv_param);

void InitQuantParam(ConvParameter *conv_param);

void ConvInferShape(ConvParameter *param, int input_h, int input_w, int *output_h, int *output_w);

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param);

}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONVOLUTION_BASE_H_
