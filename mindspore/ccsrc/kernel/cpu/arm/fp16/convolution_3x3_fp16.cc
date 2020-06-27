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

#include "kernel/cpu/arm/fp16/convolution_3x3_fp16.h"

namespace mindspore::kernel {
void ConvolutionFP16CPUKernel::ProcessFilter(const CNodePtr &kernel_node) {
  auto input_channel = conv_param_->input_channel_;
  auto output_channel = conv_param_->output_channel_;
  auto kernel_plane = conv_param_->kernel_w_ * conv_param_->kernel_h_;
  int iC8 = UP_DIV(input_channel, C8NUM);
  int oC8 = UP_DIV(output_channel, C8NUM);

  size_t tmp_size = output_channel * iC8 * C8NUM * kernel_plane * sizeof(float16_t);
  auto tmp_addr = (float16_t *)malloc(tmp_size);
  memset(tmp_addr, 0, tmp_size);
  size_t transformed_size = iC8 * C8NUM * oC8 * C8NUM * 36 * sizeof(float16_t);
  transformed_filter_addr_ = (float16_t *)malloc(transformed_size);
  memset(transformed_filter_addr_, 0, transformed_size);

  PackWeightToC8(filter_addr_,tmp_addr, conv_param_);
  Conv3x3FilterTransform(tmp_addr, transformed_filter_addr_, iC8, output_channel, kernel_plane);

  free(tmp_addr);
}

void ConvolutionFP16CPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
  ProcessFilter(kernel_node);
}

bool ConvolutionFP16CPUKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  auto input_addr = reinterpret_cast<float16_t *>(inputs[0]->addr);
  float16_t *bias_addr = nullptr;
  if (inputs.size() == 3) {
    bias_addr = reinterpret_cast<float16_t *>(inputs[2]->addr);
  } else if (inputs.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float16_t);
    auto zero_bias = static_cast<float16_t *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }

  // todo move to offline process
  int output_channel = conv_param_->output_channel_;
  int oc8 = UP_DIV(output_channel, C8NUM);
  int new_bias_size = oc8 * C8NUM * sizeof(float16_t);
  new_bias_data_ = (float16_t *)malloc(new_bias_size);
  memset(new_bias_data_, 0, new_bias_size);
  memcpy(new_bias_data_, bias_addr, output_channel * sizeof(float16_t));

  auto output_addr = reinterpret_cast<float16_t *>(outputs[0]->addr);
  Conv3x3(input_addr, transformed_filter_addr_, new_bias_data_, output_addr, conv_param_);

  return true;
}
}  // namespace mindspore::kernel