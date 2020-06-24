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

#include "kernel/cpu/arm/uint8/convolution_uint8.h"

namespace mindspore::kernel {
void ConvolutionUint8CPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
  InitQuantParam(conv_param_);
  uint8_t out_min = 0, out_max = 0;
  CalculateOutActivationRange(out_min, out_max, conv_param_);
  PackWeight(weight_data, conv_param_, packed_weight_);
}

bool ConvolutionUint8CPUKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                       const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto input_addr = reinterpret_cast<uint8_t *>(inputs[0]->addr);
  auto weight_addr = reinterpret_cast<uint8_t *>(inputs[1]->addr);
  int32_t *bias_addr = nullptr;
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
  Conv(input_addr, packed_weight_, bias_addr, output_addr, conv_param_);

  return true;
}
}  // namespace mindspore::kernel