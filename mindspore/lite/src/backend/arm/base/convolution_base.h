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
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/conv.h"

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
      : LiteKernel(parameter, inputs, outputs) {};
  ~ConvolutionBaseCPUKernel() override {
    if (bias_data_ != nullptr) {
      free(bias_data_);
    }
  };

  int Init() override;
  int InferShape();
  int ReSize() override { return 0; };
  int Run() override { return 0; };

 protected:
  void *bias_data_;
};
void InitConvParam(ConvParameter *conv_param);

void InitQuantParam(ConvParameter *conv_param);

void ConvInferShape(ConvParameter *param, int input_h, int input_w, int *output_h, int *output_w);

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param);

inline void ConvPostFunc(float *src_data, const float *bias_data, int out_channel, float fp_out_act_min,
                         float fp_out_act_max) {
  for (int i = 0; i < out_channel; i++) {
    src_data[i] += bias_data[i];
    src_data[i] = src_data[i] > fp_out_act_min ? src_data[i] : fp_out_act_min;
    src_data[i] = src_data[i] < fp_out_act_max ? src_data[i] : fp_out_act_max;
  }
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_BASE_CONVOLUTION_BASE_H_
