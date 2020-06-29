/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ACTIVATION_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ACTIVATION_H_

#include <vector>
#include "kernel/cpu/arm/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"

using mindspore::lite::ActivationType;

namespace mindspore::kernel {
inline void Relu(const float *src, int length, float *dst) {
  for (int i = 0; i < length; ++i) {
    dst[i] = src[i] > 0 ? src[i] : 0;
  }
}

inline void Relu6(const float *src, int length, float *dst) {
  for (int i = 0; i < length; ++i) {
    if (src[i] < 0) {
      dst[i] = 0;
    } else {
      dst[i] = src[i] > 6.0f ? 6.0f : src[i];
    }
  }
}

inline void LRelu(const float *src, int length, float *dst, float alpha) {
  for (int i = 0; i < length; ++i) {
    dst[i] = src[i] > (src[i] * alpha) ? src[i] : (src[i] * alpha);
  }
}

inline void Sigmoid(const float *src, int length, float *dst) {
  for (int i = 0; i < length; ++i) {
    dst[i] = 1.0f / (1.0f + exp(-src[i]));
  }
}

struct ActivationParameter : public kernel::OpParameter {
  ActivationType activation_type_{};
  float alpha_{0.01};
};

class ActivationCPUKernel : public LiteKernelMod {
 public:
  explicit ActivationCPUKernel(ActivationParameter *param)
      : LiteKernelMod(param), type_(param->activation_type_), alpha_(param->alpha_){};
  ~ActivationCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx);

  int Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  uint8_t data_shape_{0};
  std::vector<size_t> input_shape_;
  std::vector<size_t> output_shape_;
  ActivationType type_;
  float alpha_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ACTIVATION_H_