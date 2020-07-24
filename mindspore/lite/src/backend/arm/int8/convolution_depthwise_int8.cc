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

#include "src/backend/arm/int8/convolution_depthwise_int8.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
int ConvolutionDepthwiseInt8CPUKernel::InitWeightBias() {
  // init weight:
  // o, h, w, i -> o/8, h, w, i, 8; o == group, i == 1
  // int8 -> int16
  auto origin_weight = reinterpret_cast<int8_t *>(inputs_[kWeightIndex]->Data());
  int OC8 = UP_DIV(conv_param_->output_channel_, C8NUM);
  int pack_weight_size = C8NUM * OC8 * conv_param_->kernel_h_ * conv_param_->kernel_w_;
  packed_weight_ = reinterpret_cast<int16_t *>(malloc(pack_weight_size * sizeof(int16_t)));

  auto weight_zp = conv_param_->conv_quant_arg_.quant_args_[1]->zp_;
  int unit = conv_param_->kernel_h_ * conv_param_->kernel_w_;
  for (int c = 0; c < conv_param_->output_channel_; c++) {
    int c4_block_num = c / C8NUM;
    int c4_block_rem = c % C8NUM;
    auto src_c = origin_weight + c * unit;
    auto dst_c = packed_weight_ + c4_block_num * unit * C8NUM;
    for (int k = 0; k < unit; k++) {
      auto src_kernel = src_c + k;
      auto dst_kernel = dst_c + C8NUM * k + c4_block_rem;
      *dst_kernel = (int16_t)((int32_t)(src_kernel[0]) - weight_zp);
    }
  }

  // init bias
  bias_data_ = reinterpret_cast<int32_t *>(malloc(C8NUM * OC8 * sizeof(int32_t)));
  memset(bias_data_, 0, C8NUM * OC8 * sizeof(int32_t));
  if (inputs_.size() == kInputSize2) {
    auto ori_bias = reinterpret_cast<float *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias, conv_param_->output_channel_ * sizeof(int32_t));
  }

  // malloc packed input buffer
  int pack_input_size = conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ * C8NUM * OC8;
  packed_input_ = reinterpret_cast<int8_t *>(malloc(pack_input_size * sizeof(int8_t)));
  return RET_OK;
}

int ConvolutionDepthwiseInt8CPUKernel::Init() {
  // todo yangruoqi, uint8 input: uint8 - zp -> int8
  // conv base init
  ConvolutionBaseCPUKernel::Init();

  // init sliding window param
  // optimize for input NHWC
  sliding = new SlidingWindowParam;
  InitSlidingParam(sliding, conv_param_, C8NUM);

  // init weight and bias
  auto ret = InitWeightBias();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Depthwise int8 InitWeightBias error!";
    return ret;
  }
  return RET_OK;
}

int ConvolutionDepthwiseInt8CPUKernel::ReSize() { return RET_OK; }

int ConvolutionDepthwiseInt8CPUKernel::Run() {
  if (conv_param_->input_channel_ != conv_param_->output_channel_) {
    MS_LOG(ERROR) << "Only support input channel equals output channel.";
    return RET_ERROR;
  }

  // assume input format: N H W C
  // pack input: to N C8 H W 8
  auto input_tensor = inputs_.at(kInputIndex);
  auto input_addr = reinterpret_cast<int8_t *>(input_tensor->Data());
  PackNHWCToNC8HW8Int8(packed_input_, input_addr, conv_param_->input_batch_,
                       conv_param_->input_h_ * conv_param_->input_w_, conv_param_->input_channel_);

  auto output_addr = reinterpret_cast<int8_t *>(outputs_.at(kOutputIndex)->Data());
//  ConvDwInt8(output_addr, packed_input_, packed_weight_, reinterpret_cast<int32_t *>(bias_data_), conv_param_, sliding,
//             0);

  return RET_OK;
}
}  // namespace mindspore::kernel
