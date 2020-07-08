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
#include "schema/anf_ir_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/opclib/opclib.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;

namespace mindspore::kernel {
//void ConvolutionDepthwiseCPUKernel::InitKernel(const CNodePtr &kernel_node) {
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
  auto weight_tensor = inputs_.at(kWeightIndex);
  auto weight_addr = reinterpret_cast<float *>(weight_tensor->Data());
  float *bias_addr = nullptr;
  if (inputs_.size() == kInputSize2) {
    bias_addr = reinterpret_cast<float *>(inputs_.at(kBiasIndex)->Data());
  } else if (inputs_.size() == kInputSize1) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs_.at(kOutputIndex)->Data());

  DwConv(input_addr, weight_addr, bias_addr, output_addr, conv_param_);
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

REG_OP(kCPU, PrimitiveType_DepthwiseConv2D, CpuConvDwFp32KernelCreator)
}  // namespace mindspore::kernel
