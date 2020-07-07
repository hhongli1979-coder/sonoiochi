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

#include "src/backend/arm/uint8/convolution_uint8.h"
#include "schema/anf_ir_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionUint8CPUKernel::Init() {
  auto conv_param = (ConvParameter *)opParameter;
  conv_param->output_batch_ = this->outputs_.front()->shape().at(kNHWC_N);
  conv_param->input_batch_ = this->inputs_.front()->shape().at(kNHWC_N);
  conv_param->input_h_ = this->inputs_.front()->shape().at(kNHWC_H);
  conv_param->input_w_ = this->inputs_.front()->shape().at(kNHWC_W);
  conv_param->input_channel_ = this->inputs_.front()->shape().at(kNHWC_C);
  conv_param->output_channel_ = this->inputs_.at(kWeightIndex)->shape().at(kNHWC_N);
  auto origin_weight = reinterpret_cast<uint8_t *>(inputs_.at(kWeightIndex)->Data());
  packed_weight_ = new Packed;
  PackWeightUint8(origin_weight, (ConvParameter *)opParameter, packed_weight_);
  return 0;
}

int ConvolutionUint8CPUKernel::ReSize() { return 0; }

int ConvolutionUint8CPUKernel::Run() {
  auto input_addr = reinterpret_cast<uint8_t *>(inputs_.at(kInputIndex)->Data());
  int32_t *bias_addr = nullptr;
  if (inputs_.size() == kInputSize2) {
    bias_addr = reinterpret_cast<int32_t *>(inputs_.at(kBiasIndex)->Data());
  } else if (inputs_.size() == kInputSize1) {
    size_t bias_size = ((ConvParameter *)opParameter)->output_channel_ * sizeof(int32_t);
    auto zero_bias = static_cast<int32_t *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_LOG(ERROR) << "inputs size should be 2 or 3.";
  }

  auto output_addr = reinterpret_cast<uint8_t *>(outputs_.at(kOutputIndex)->Data());
  ConvUint8(input_addr, packed_weight_, bias_addr, output_addr, ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernel *CpuConvUint8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                              const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                              const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionUint8CPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}

}  // namespace mindspore::kernel