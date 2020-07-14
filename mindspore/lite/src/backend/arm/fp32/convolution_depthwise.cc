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
#include "src/backend/arm/opclib/opclib.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;

namespace mindspore::kernel {
// void ConvolutionDepthwiseCPUKernel::InitKernel(const CNodePtr &kernel_node) {
//  MS_EXCEPTION_IF_NULL(kernel_node);
//  InitConvParam(kernel_node, conv_param_);
//}

int ConvolutionDepthwiseCPUKernel::Init() {
  auto in_tensor = inputs_[kInputIndex];
  conv_param_->input_batch_ = in_tensor->shape()[kNHWC_N];
  conv_param_->input_h_ = in_tensor->shape()[kNHWC_H];
  conv_param_->input_w_ = in_tensor->shape()[kNHWC_W];
  conv_param_->input_channel_ = in_tensor->shape()[kNHWC_C];
  auto out_tensor = outputs_[kOutputIndex];
  conv_param_->output_batch_ = out_tensor->shape()[kNHWC_N];
  conv_param_->output_h_ = out_tensor->shape()[kNHWC_H];
  conv_param_->output_w_ = out_tensor->shape()[kNHWC_W];
  conv_param_->output_channel_ = out_tensor->shape()[kNHWC_C];

  // weight: o, h, w, i; o == group, i == 1
  auto origin_weight = reinterpret_cast<float *>(inputs_.at(kWeightIndex)->Data());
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
  return 0;
}

int ConvolutionDepthwiseCPUKernel::ReSize() { return 0; }

int ConvolutionDepthwiseCPUKernel::Run() {
  if (conv_param_->input_channel_ != conv_param_->output_channel_) {
    printf("Only support input channel equals output channel.\n");
    return -1;
  }
  auto input_tensor = inputs_.at(kInputIndex);
  auto input_addr = reinterpret_cast<float *>(input_tensor->Data());

  // todo
  // input: nhwc -> nc4hw4
  int IC4 = UP_DIV(conv_param_->input_channel_, C4NUM);
  int pack_input_size = C4NUM * IC4 * conv_param_->input_h_ * conv_param_->input_w_;
  float *packed_input = reinterpret_cast<float *>(malloc(pack_input_size * sizeof(float)));
  memset(packed_input, 0, pack_input_size * sizeof(float));
  PackNHWCToNC4HW4Fp32(input_addr, packed_input, conv_param_->input_batch_,
                       conv_param_->input_h_ * conv_param_->input_w_, conv_param_->input_channel_);

  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  DwConvC4(packed_input, packed_weight_, (float *)bias_data_, output_addr, conv_param_);
  return 0;
}

kernel::LiteKernel *CpuConvDwFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionDepthwiseCPUKernel((OpParameter *)opParameter, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_DepthwiseConv2D, CpuConvDwFp32KernelCreator)
}  // namespace mindspore::kernel
