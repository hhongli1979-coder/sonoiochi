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

#include "src/backend/arm/fp32/convolution_depthwise.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/opclib/conv_depthwise.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;

namespace mindspore::kernel {
int ConvolutionDepthwiseCPUKernel::Init() {
  // init weight: o, h, w, i; o == group, i == 1
  auto weight_tensor = inputs_[kWeightIndex];
  auto origin_weight = reinterpret_cast<float *>(weight_tensor->Data());
  int OC4 = UP_DIV(conv_param_->output_channel_, C4NUM);
  int pack_weight_size = C4NUM * OC4 * conv_param_->kernel_h_ * conv_param_->kernel_w_;

  packed_weight_ = reinterpret_cast<float *>(malloc(pack_weight_size * sizeof(float)));
  memset(packed_weight_, 0, pack_weight_size * sizeof(float));
  PackNCHWToNC4HW4Fp32(origin_weight, packed_weight_, 1, conv_param_->kernel_h_ * conv_param_->kernel_w_,
                       conv_param_->output_channel_);

  // init bias
  bias_data_ = reinterpret_cast<float *>(malloc(C4NUM * OC4 * sizeof(float)));
  memset(bias_data_, 0, C4NUM * OC4 * sizeof(float));
  if (inputs_.size() == kInputSize2) {
    auto ori_bias = reinterpret_cast<float *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias, conv_param_->output_channel_ * sizeof(float));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }

  // malloc pack input buffer
  int IC4 = UP_DIV(conv_param_->input_channel_, C4NUM);
  int pack_input_size = C4NUM * IC4 * conv_param_->input_h_ * conv_param_->input_w_;
  packed_input_ = reinterpret_cast<float *>(malloc(pack_input_size * sizeof(float)));
  memset(packed_input_, 0, pack_input_size * sizeof(float));
  MS_ASSERT(outputs_.size() == 1);
  outputs_.front()->SetFormat(schema::Format_NC4HW4);
  return RET_OK;
}

int ConvolutionDepthwiseCPUKernel::ReSize() { return 0; }

int ConvolutionDepthwiseCPUKernel::Run() {
  if (conv_param_->input_channel_ != conv_param_->output_channel_) {
    printf("Only support input channel equals output channel.\n");
    return RET_ERROR;
  }
  auto input_tensor = inputs_.at(kInputIndex);
  auto input_addr = reinterpret_cast<float *>(input_tensor->Data());

  // input: nhwc -> nc4hw4
  PackNHWCToNC4HW4Fp32(input_addr, packed_input_, conv_param_->input_batch_,
                       conv_param_->input_h_ * conv_param_->input_w_, conv_param_->input_channel_);

  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  DwConvC4(packed_input_, packed_weight_, reinterpret_cast<float *>(bias_data_), output_addr, conv_param_);
  return RET_OK;
}
}  // namespace mindspore::kernel
