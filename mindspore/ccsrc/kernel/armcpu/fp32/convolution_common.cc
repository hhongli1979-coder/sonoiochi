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

#include "kernel/armcpu/fp32/convolution_common.h"
#include "common/utils.h"

namespace mindspore {
namespace kernel {
void ConvolutionConmmonFp32ARMCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
}

inline void Im2ColPack(float *input_data, Im2ColParameter *im2col_param) {}

inline void PackWeight(float *weight_data, ConvParameter *conv_param) {}

inline void Conv(float *input_data, float *weight_data, float *bias_data, float *output_data,
                 ConvParameter *conv_param) {
  // Implement convolution with NHWC format

  // prepare packed weight
  PackWeight(weight_data, conv_param);

  // Init im2col params
  Im2ColParameter *im2col_param;
  InitIm2ColParam(conv_param, im2col_param);

  // Do im2col with packing for input
  Im2ColPack(input_data, im2col_param);

  // Gemm part
}

bool ConvolutionConmmonFp32ARMCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                                                const std::vector<AddressPtr> &workspace,
                                                const std::vector<AddressPtr> &outputs) {
  auto input_addr = reinterpret_cast<float *>(inputs[0]->addr);
  auto weight_addr = reinterpret_cast<float *>(inputs[1]->addr);
  float *bias_addr;
  if (inputs.size() == 3) {
    bias_addr = reinterpret_cast<float *>(inputs[2]->addr);
  } else if (inputs.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs[0]->addr);
  Conv(input_addr, weight_addr, bias_addr, output_addr, conv_param_);

  return true;
}
}  // namespace kernel
}  // namespace mindspore
