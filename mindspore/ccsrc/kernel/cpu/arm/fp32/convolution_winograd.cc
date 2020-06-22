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

#include "kernel/cpu/arm/fp32/convolution_winograd.h"

namespace mindspore::kernel {
void ConvolutionWinogradCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  float out_min = 0.0f, out_max = 0.0f;
  CalculateOutActivationRange(out_min, out_max, conv_param_);
  InitConvParam(kernel_node, conv_param_);
  SelectOutputUnit(conv_param_);
}

bool ConvolutionWinogradCPUKernel::Launch(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &workspace,
                                          const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto input_addr = reinterpret_cast<float *>(inputs[0]->addr);
  auto weight_addr = reinterpret_cast<float *>(inputs[1]->addr);
  float *bias_addr = nullptr;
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

  ConvWinogard(input_addr, weight_addr, bias_addr, output_addr, conv_param_, output_unit);

  return true;
}
}  // namespace mindspore::kernel