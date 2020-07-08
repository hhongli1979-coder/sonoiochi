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

#include "src/backend/arm/uint8/convolution_3x3_uint8.h"
<<<<<<< HEAD
#include "schema/anf_ir_generated.h"
=======
#include "schema/ms_generated.h"
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
#include "src/kernel_registry.h"
#include "src/backend/arm/base/convolution_common.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
// using mindspore::lite::REG_OP;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
void Convolution3x3Uint8CPUKernel::ProcessFilter(const CNodePtr &kernel_node) {
  auto input_channel = ((ConvParameter *)opParameter)->input_channel_;
  auto output_channel = ((ConvParameter *)opParameter)->output_channel_;
  auto kernel_plane = ((ConvParameter *)opParameter)->kernel_w_ * ((ConvParameter *)opParameter)->kernel_h_;
  int iC8 = UP_DIV(input_channel, C8NUM);
  int oC4 = UP_DIV(output_channel, C4NUM);

  size_t tmp_size = output_channel * iC8 * C8NUM * kernel_plane * sizeof(int16_t);
  auto tmp_addr = (int16_t *)malloc(tmp_size);
  memset(tmp_addr, 0, tmp_size);
  size_t transformed_size = iC8 * C8NUM * oC4 * C4NUM * 16 * sizeof(int16_t);
  transformed_filter_addr_ = (int16_t *)malloc(transformed_size);
  memset(transformed_filter_addr_, 0, transformed_size);

  PackWeightToC8Uint8(filter_addr_, tmp_addr, ((ConvParameter *)opParameter));
  Conv3x3Uint8FilterTransform(tmp_addr, transformed_filter_addr_, iC8, output_channel, kernel_plane);

  free(tmp_addr);
}

void Convolution3x3Uint8CPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
  // todo
  ProcessFilter(kernel_node);
}

int Convolution3x3Uint8CPUKernel::Init() { return 0; }

int Convolution3x3Uint8CPUKernel::InferShape() { return 0; }

int Convolution3x3Uint8CPUKernel::ReSize() { return 0; }

int Convolution3x3Uint8CPUKernel::Run() {
  auto input_addr = reinterpret_cast<uint8_t *>(inputs_.at(0)->Data());
  int32_t *bias_addr = nullptr;
  if (inputs_.size() == 3) {
    bias_addr = reinterpret_cast<int32_t *>(inputs_.at(2)->Data());
  } else if (inputs_.size() == 2) {
    size_t bias_size = ((ConvParameter *)opParameter)->output_channel_ * sizeof(int32_t);
    auto zero_bias = static_cast<int32_t *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_LOG(ERROR) << "inputs size should be 2 or 3.";
  }

  // todo move to offline process
  int output_channel = ((ConvParameter *)opParameter)->output_channel_;
  int oc4 = UP_DIV(output_channel, C4NUM);
  int new_bias_size = oc4 * C4NUM * sizeof(int32_t);
  new_bias_data_ = (int32_t *)malloc(new_bias_size);
  memset(new_bias_data_, 0, new_bias_size);
  memcpy(new_bias_data_, bias_addr, output_channel * sizeof(int32_t));

  auto output_addr = reinterpret_cast<uint8_t *>(outputs_.at(0)->Data());
  Conv3x3Uint8(input_addr, transformed_filter_addr_, new_bias_data_, output_addr, ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernel *CpuConv3x3Uint8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                    const std::vector<tensor::Tensor *> &outputs,
<<<<<<< HEAD
                                                    OpParameter *opParameter, const lite::Context *ctx,
=======
                                                    const OpParameter *opParameter, const lite::Context *ctx,
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
                                                    const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new Convolution3x3Uint8CPUKernel((OpParameter *)opParameter, inputs, outputs);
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