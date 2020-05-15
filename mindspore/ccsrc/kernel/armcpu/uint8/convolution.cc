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

#include "kernel/armcpu/uint8/convolution.h"

namespace mindspore {
namespace kernel {
void ConvolutionUint8ARMCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
  uint8_t out_min, out_max;
  CalculateOutActivationRange(out_min, out_max, conv_param_);
  InitIm2ColParam(conv_param_, im2col_param_);
}

inline void Conv(uint8_t *input_data, uint8_t *weight_data, int32_t *bias_data, uint8_t *output_data,
                 ConvParameter *conv_param, Im2ColParameter *im2col_param) {
  // prepare packed weight
  Packed *packed_weight;
  PackWeight(weight_data, conv_param, packed_weight);

  // Do im2col with packing for input
  Packed *packed_input;
  Im2ColPack(input_data, im2col_param, packed_input);

  // Gemm part including bias add && activation fusion
  Gemm(packed_input, packed_weight, output_data, conv_param, bias_data);
}

bool ConvolutionUint8ARMCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &workspace,
                                          const std::vector<AddressPtr> &outputs) {
  auto input_addr = reinterpret_cast<uint8_t *>(inputs[0]->addr);
  auto weight_addr = reinterpret_cast<uint8_t *>(inputs[1]->addr);
  int32_t *bias_addr;
  if (inputs.size() == 3) {
    bias_addr = reinterpret_cast<int32_t *>(inputs[2]->addr);
  } else if (inputs.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(int32_t);
    auto zero_bias = static_cast<int32_t *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }

  auto output_addr = reinterpret_cast<uint8_t *>(outputs[0]->addr);
  Conv(input_addr, weight_addr, bias_addr, output_addr, conv_param_, im2col_param_);

  return true;
}
}  // namespace kernel
}  // namespace mindspore