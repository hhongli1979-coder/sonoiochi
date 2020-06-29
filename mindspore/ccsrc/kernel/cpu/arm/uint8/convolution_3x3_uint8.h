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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_UINT8_CONVOLUTION_3X3_UINT8_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_UINT8_CONVOLUTION_3X3_UINT8_H

#include <vector>
#include "kernel/cpu/arm/lite_kernel.h"
#include "mindspore/ccsrc/kernel/cpu/arm/optimized/optimized_op.h"
#include "mindspore/ccsrc/kernel/cpu/arm/quantization/quantize.h"
#include "kernel/cpu/arm/optimized/winograd_transform.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore::kernel {
class Convolution3x3Uint8CPUKernel : public LiteKernelMod {
 public:
  explicit Convolution3x3Uint8CPUKernel(ConvParameter *parameter) : LiteKernelMod(parameter){};
  ~Convolution3x3Uint8CPUKernel() override {
    delete conv_param_;
    free(transformed_filter_addr_);
    free(new_bias_data_);
  };
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx);

  int Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  uint8_t data_shape_{0};
  std::vector<size_t> input_shape_;
  std::vector<size_t> weight_shape_;
  std::vector<size_t> bias_shape_;
  std::vector<size_t> output_shape_;
  ConvParameter *conv_param_{};
  uint8_t *filter_addr_{};
  int16_t *transformed_filter_addr_{};
  int32_t *new_bias_data_{};

  void ProcessFilter(const CNodePtr &kernel_node);
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_UINT8_CONVOLUTION_3X3_UINT8_H
