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

#include "schema/model_generated.h"
#include "src/backend/arm/int8/convolution_3x3_int8.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
void ProcessFilterUint8(uint8_t *origin_weight, int16_t *dst_weight, ConvParameter *conv_param) {
  auto input_channel = conv_param->input_channel_;
  auto output_channel = conv_param->output_channel_;
  auto kernel_plane = conv_param->kernel_w_ * conv_param->kernel_h_;
  int iC8 = UP_DIV(input_channel, C8NUM);

  size_t tmp_size = output_channel * iC8 * C8NUM * kernel_plane * sizeof(int16_t);
  auto tmp_addr = (int16_t *)malloc(tmp_size);
  memset(tmp_addr, 0, tmp_size);
  PackWeightToC8Int8(origin_weight, tmp_addr, conv_param);
  Conv3x3Int8FilterTransform(tmp_addr, dst_weight, iC8, output_channel, kernel_plane);

  free(tmp_addr);
}

int Convolution3x3Int8CPUKernel::Init() {
  ConvolutionBaseCPUKernel::Init();
  auto input_channel = ((ConvParameter *)opParameter)->input_channel_;
  auto output_channel = ((ConvParameter *)opParameter)->output_channel_;
  int iC8 = UP_DIV(input_channel, C8NUM);
  int oC4 = UP_DIV(output_channel, C4NUM);
  // init weight
  size_t transformed_size = iC8 * C8NUM * oC4 * C4NUM * 16 * sizeof(int16_t);
  transformed_filter_addr_ = (int16_t *)malloc(transformed_size);
  memset(transformed_filter_addr_, 0, transformed_size);
  auto weight_data = reinterpret_cast<uint8_t *>(inputs_.at(kWeightIndex)->Data());
  ProcessFilterUint8(weight_data, transformed_filter_addr_, (ConvParameter *)opParameter);

  // init bias
  size_t new_bias_size = oC4 * C4NUM * sizeof(int32_t);
  bias_data_ = reinterpret_cast<int32_t *>(malloc(new_bias_size));
  memset(bias_data_, 0, new_bias_size);
  if (inputs_.size() == kInputSize2) {
    auto ori_bias_addr = reinterpret_cast<int32_t *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias_addr, output_channel * sizeof(int32_t));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }
  return 0;
}

int Convolution3x3Int8CPUKernel::ReSize() { return 0; }

int Convolution3x3Int8CPUKernel::Run() {
  auto input_addr = reinterpret_cast<uint8_t *>(inputs_.at(kInputIndex)->Data());
  auto output_addr = reinterpret_cast<uint8_t *>(outputs_.at(kOutputIndex)->Data());

  int in_batch = ((ConvParameter *)opParameter)->input_batch_;
  int in_channel = ((ConvParameter *)opParameter)->input_channel_;
  int input_w = ((ConvParameter *)opParameter)->input_w_;
  int input_h = ((ConvParameter *)opParameter)->input_h_;
  int ic8 = UP_DIV(in_channel, C8NUM);
  size_t c8_input_size = in_batch * input_h * input_w * ic8 * C8NUM * sizeof(int16_t);
  input_data_ = reinterpret_cast<int16_t *>(malloc(c8_input_size));
  memset(input_data_, 0, c8_input_size);
  PackInputToC8Int8(input_addr, input_data_, (ConvParameter *)opParameter);

  Conv3x3Int8(input_data_, transformed_filter_addr_, reinterpret_cast<int32_t *>(bias_data_), output_addr,
               ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernel *CpuConv3x3Int8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                 const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                 const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new Convolution3x3Int8CPUKernel((OpParameter *)opParameter, inputs, outputs);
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