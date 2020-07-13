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

#include "src/backend/arm/fp32/convolution.h"
#include "src/backend/arm/base/layout_transform.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionCPUKernel::Init() {
  ConvolutionBaseCPUKernel::Init();
  auto conv_param = (ConvParameter *)opParameter;
  int tile_num = 8;
  int inchannel_block = 4;
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_channel = conv_param->output_channel_;
  int oc8 = UP_DIV(out_channel, C8NUM);
  int kernel_block = UP_DIV(out_channel, tile_num);
  int channel_block = UP_DIV(in_channel, inchannel_block);
  int kernel_plane = kernel_h * kernel_w;
  int pack_weight_size = kernel_block * channel_block * tile_num * inchannel_block * kernel_plane;

  // init weight
  auto origin_weight = reinterpret_cast<float *>(inputs_.at(kWeightIndex)->Data());
  packed_weight_ = reinterpret_cast<float *>(malloc(pack_weight_size * sizeof(float)));
  memset(packed_weight_, 0, pack_weight_size * sizeof(float));
  PackWeightFp32(origin_weight, (ConvParameter *)opParameter, packed_weight_);

  // init bias
  bias_data_ = reinterpret_cast<float *>(malloc(oc8 * C8NUM * sizeof(float)));
  memset(bias_data_, 0, oc8 * C8NUM * sizeof(float));
  if (inputs_.size() == kInputSize2) {
    auto ori_bias = reinterpret_cast<float *>(inputs_.at(kBiasIndex)->Data());
    memcpy(bias_data_, ori_bias, out_channel * sizeof(float));
  } else {
    MS_ASSERT(inputs_.size() == kInputSize1);
  }

  // malloc packed_inputs
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_num);
  int unit_size = kernel_plane * channel_block * C4NUM;
  int packed_input_size = output_tile_count * tile_num * unit_size;
  packed_input_ = (float *)malloc(in_batch * packed_input_size * sizeof(float));
  memset(packed_input_, 0, in_batch * packed_input_size * sizeof(float));
  ic_remainder_ = in_channel % C4NUM;
  if (ic_remainder_ != 0) {
    nhwc4_input_ = reinterpret_cast<float *>(malloc(ic4 * C4NUM * in_batch * in_h * in_w * sizeof(float)));
    memset(nhwc4_input_, 0, ic4 * C4NUM * in_batch * in_h * in_w * sizeof(float));
  } else {
    // do nothing
  }

  // tmp out
  tmp_output_block_ = (float *)malloc(tile_num * out_channel * sizeof(float));
  return 0;
}

int ConvolutionCPUKernel::ReSize() { return 0; }

int ConvolutionCPUKernel::CheckLayout(tensor::Tensor *input_tensor) {
  // input format should be NHWC, if not, transpose it.
  // todo
  auto input_format = input_tensor->GetFormat();
  if (input_format != schema::Format_NHWC) {
    switch (input_format) {
      case schema::Format_NCHW:
        break;
      case schema::Format_NC4HW4:
        break;
      default:
        break;
    }
    input_tensor->SetFormat(schema::Format_NHWC);
  } else {
    // do nothing
  }
  return 0;
}

float *ConvolutionCPUKernel::ChooseInput() {
  auto conv_param = (ConvParameter *)opParameter;
  int in_batch = conv_param->input_batch_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int in_channel = conv_param->input_channel_;

  auto input_tensor = inputs_.at(kInputIndex);
  auto ret = CheckLayout(input_tensor);
  if (ret != 0) {
    MS_LOG(ERROR) << "Check layout failed.";
    return nullptr;
  }
  auto ori_input = reinterpret_cast<float *>(input_tensor->Data());
  float *input_addr;
  if (ic_remainder_ == 0) {
    input_addr = ori_input;
  } else {
    for (int b = 0; b < in_batch; b++) {
      int batch_offset = b * in_channel * in_h * in_w;
      int nhwc4_batch_offset = b * UP_DIV(in_channel, C4NUM) * C4NUM * in_h * in_w;
      for (int i = 0; i < in_h * in_w; i++) {
        memcpy(nhwc4_input_ + nhwc4_batch_offset, ori_input + batch_offset, in_channel * sizeof(float));
      }
    }
    input_addr = nhwc4_input_;
  }
  return input_addr;
}

int ConvolutionCPUKernel::Run() {
  auto input_addr = ChooseInput();
  MS_ASSERT(input_addr != nullptr);
  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  ConvFp32(input_addr, packed_input_, packed_weight_, reinterpret_cast<float *>(bias_data_), tmp_output_block_,
           output_addr, (ConvParameter *)opParameter);
  return 0;
}

kernel::LiteKernel *CpuConvFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionCPUKernel((OpParameter *)opParameter, inputs, outputs);

  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Conv2D, CpuConvFp32KernelCreator)
}  // namespace mindspore::kernel
