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

#include "src/backend/arm/int8/convolution_int8.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionInt8CPUKernel::Init() {
  ConvolutionBaseCPUKernel::Init();
  auto conv_param = (ConvParameter *)opParameter;
  int8_t filter_zp = conv_param->quant_arg_.weight_zero_point_ - 128;
  int8_t input_zp = conv_param->quant_arg_.input_zero_point_ - 128;
  conv_param->quant_arg_.weight_zero_point_ = filter_zp;
  conv_param->quant_arg_.input_zero_point_ = input_zp;
  int tile_num = 4;
  int inchannel_block = 4;
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int out_channel = conv_param->output_channel_;
  int oc4 = UP_DIV(out_channel, C4NUM);
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, BLOCK);
  int kernel_plane = kernel_h * kernel_w;
  int pack_weight_size = kernel_block * channel_block * tile_num * inchannel_block * kernel_plane;

  // init weight
  auto origin_weight = reinterpret_cast<uint8_t *>(inputs_.at(kWeightIndex)->Data());
  packed_weight_ = reinterpret_cast<int8_t *>(malloc(pack_weight_size));
  memset(packed_weight_, filter_zp, pack_weight_size);
  int32_t weight_sum[out_channel];
  for (int i = 0; i < out_channel; i++) weight_sum[i] = filter_zp * ic4 * C4NUM * kernel_plane;
  PackWeightInt8(origin_weight, (ConvParameter *)opParameter, packed_weight_, weight_sum);

  // init bias
  bias_data_ = reinterpret_cast<int32_t *>(malloc(oc4 * C4NUM * sizeof(int32_t)));
  memset(bias_data_, 0, oc4 * C4NUM * sizeof(int32_t));
  if (inputs_.size() == kInputSize2) {
    auto ori_bias = reinterpret_cast<int32_t *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias, out_channel * sizeof(int32_t));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }
  int32_t *bias_data = reinterpret_cast<int32_t *>(bias_data_);
  int c4_kernel_plane_size = kernel_plane * ic4 * C4NUM;
  for (int i = 0; i < out_channel; i++) {
    bias_data[i] += filter_zp * input_zp * c4_kernel_plane_size - weight_sum[i] * input_zp;
  }
  return 0;
}

int ConvolutionInt8CPUKernel::ReSize() { return 0; }

int ConvolutionInt8CPUKernel::Run() {
  auto input_addr = reinterpret_cast<uint8_t *>(inputs_.at(kInputIndex)->Data());
  auto output_addr = reinterpret_cast<uint8_t *>(outputs_.at(kOutputIndex)->Data());
  ConvInt8(input_addr, packed_weight_, reinterpret_cast<int32_t *>(bias_data_), output_addr,
           ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernel *CpuConvInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionInt8CPUKernel((OpParameter *)opParameter, inputs, outputs);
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