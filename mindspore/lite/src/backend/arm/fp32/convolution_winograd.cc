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

#include "src/backend/arm/fp32/convolution_winograd.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionWinogradCPUKernel::Init() { return 0; }

int ConvolutionWinogradCPUKernel::ReSize() { return 0; }

int ConvolutionWinogradCPUKernel::Run() {
  auto input_tensor = inputs_.at(kInputIndex);
  auto input_addr = reinterpret_cast<float *>(input_tensor->Data());
  auto weight_addr = reinterpret_cast<float *>(inputs_.at(kWeightIndex)->Data());
  float *bias_addr = nullptr;
  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  ConvWinogardFp32(input_addr, weight_addr, bias_addr, output_addr, ((ConvParameter *)opParameter), output_unit_);
  return 0;
}
}  // namespace mindspore::kernel