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

#include "src/backend/arm/fp16/convolution_3x3_fp16.h"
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
void ProcessFilterFp16(float16_t *origin_weight, float16_t *dst_weight, ConvParameter *conv_param) {
  auto input_channel = conv_param->input_channel_;
  auto output_channel = conv_param->output_channel_;
  auto kernel_plane = conv_param->kernel_w_ * conv_param->kernel_h_;
  int iC4 = UP_DIV(input_channel, C4NUM);
  int oC8 = UP_DIV(output_channel, C8NUM);

  size_t tmp_size = output_channel * iC4 * C4NUM * kernel_plane * sizeof(float16_t);
  auto tmp_addr = (float16_t *)malloc(tmp_size);
  memset(tmp_addr, 0, tmp_size);

  PackWeightToC4Fp16(origin_weight, tmp_addr, conv_param);
  Conv3x3Fp16FilterTransform(tmp_addr, dst_weight, iC4, output_channel, kernel_plane);

  free(tmp_addr);
}

int Convolution3x3FP16CPUKernel::Init() {
  // todo other initialization
  auto input_channel = ((ConvParameter *)opParameter)->input_channel_;
  auto output_channel = ((ConvParameter *)opParameter)->output_channel_;
  int iC8 = UP_DIV(input_channel, C8NUM);
  int oC8 = UP_DIV(output_channel, C8NUM);
  size_t transformed_size = iC8 * C8NUM * oC8 * C8NUM * 36 * sizeof(float16_t);
  transformed_filter_addr_ = (float16_t *)malloc(transformed_size);
  memset(transformed_filter_addr_, 0, transformed_size);

  float16_t * weight_data = reinterpret_cast<float16_t *>(inputs_.at(1)->Data());
  ProcessFilterFp16(weight_data, transformed_filter_addr_, (ConvParameter *)opParameter);
  return 0;
}

int Convolution3x3FP16CPUKernel::InferShape() {
  if (2 != this->inputs_.size() && 3 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two or three inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *input_tensor = inputs_.front();
  auto *weight_tensor = inputs_.at(1);
  auto *out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  auto in_shape = input_tensor->shape();
  int input_h = in_shape.at(1);
  int input_w = in_shape.at(2);
  int output_w = 0, output_h = 0;

  ConvInferShape((ConvParameter *)opParameter, input_h, input_w, &output_h, &output_w);

  std::vector<int> out_shape{input_tensor->shape()};
  out_shape.at(1) = output_h;
  out_shape.at(2) = output_w;
  out_shape.at(3) = weight_tensor->shape()[3];
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return 0;
}

int Convolution3x3FP16CPUKernel::ReSize() { return 0; }

int Convolution3x3FP16CPUKernel::Run() {
  auto input_tensor = inputs_.at(0);
  auto input_addr = reinterpret_cast<float16_t *>(input_tensor->Data());
  float16_t *bias_addr = nullptr;
  if (inputs_.size() == 3) {
    bias_addr = reinterpret_cast<float16_t *>(inputs_.at(2)->Data());
  } else if (inputs_.size() == 2) {
    size_t bias_size = ((ConvParameter *)opParameter)->output_channel_ * sizeof(float16_t);
    auto zero_bias = static_cast<float16_t *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_LOG(ERROR) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float16_t *>(outputs_.at(0)->Data());

  // todo move to offline process
  int output_channel = ((ConvParameter *)opParameter)->output_channel_;
  int oc8 = UP_DIV(output_channel, C8NUM);
  int new_bias_size = oc8 * C8NUM * sizeof(float16_t);
  new_bias_data_ = (float16_t *)malloc(new_bias_size);
  memset(new_bias_data_, 0, new_bias_size);
  memcpy(new_bias_data_, bias_addr, output_channel * sizeof(float16_t));
  Conv3x3Fp16(input_addr, transformed_filter_addr_, new_bias_data_, output_addr, ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernel *CpuConv3x3Fp16KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs,
                                                OpParameter *opParameter, const lite::Context *ctx,
                                                const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  auto *kernel = new Convolution3x3FP16CPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveT>(opParameter->type));
    delete kernel;
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveT>(opParameter->type));
    delete kernel;
    return nullptr;
  }
  return kernel;
}
}  // namespace mindspore::kernel