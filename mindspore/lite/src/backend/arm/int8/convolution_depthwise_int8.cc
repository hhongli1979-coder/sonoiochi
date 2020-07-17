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
#include "src/backend/arm/opclib/opclib.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
int ConvolutionDepthwiseInt8CPUKernel::Init() {
  // pack weight: o, h, w, i; o == group, i == 1

  // init bias

  // malloc pack input buffer
  return RET_OK;
}

int ConvolutionDepthwiseInt8CPUKernel::ReSize() { return RET_OK; }

int ConvolutionDepthwiseInt8CPUKernel::Run() {
  if (conv_param_->input_channel_ != conv_param_->output_channel_) {
    MS_LOG(ERROR) << "Only support input channel equals output channel.";
    return RET_ERROR;
  }
  auto input_tensor = inputs_.at(kInputIndex);
  auto input_addr = reinterpret_cast<uint8_t *>(input_tensor->Data());

  // pack input: nhwc -> nc4hw4

  auto output_addr = reinterpret_cast<uint8_t *>(outputs_.at(kOutputIndex)->Data());

  //  DwConvInt8
  return RET_OK;
}
}  // namespace mindspore::kernel
