/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/arm/fp32/convolution_depthwise.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"
#include "kernel/cpu/arm/opclib/opclib.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpT_DepthwiseConv2D;

namespace mindspore::kernel {
void ConvolutionDepthwiseCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
}

int ConvolutionDepthwiseCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                                        const std::vector<tensor::Tensor *> &outputs) {
  LiteKernelMod::Init(inputs, outputs);
  auto in_tensor = inputs[0];
  conv_param_->input_batch_ = in_tensor->shape()[0];
  conv_param_->input_h_ = in_tensor->shape()[1];
  conv_param_->input_w_ = in_tensor->shape()[2];
  conv_param_->input_channel_ = in_tensor->shape()[3];
  auto out_tensor = outputs[0];
  conv_param_->output_batch_ = out_tensor->shape()[0];
  conv_param_->output_h_ = out_tensor->shape()[1];
  conv_param_->output_w_ = out_tensor->shape()[2];
  conv_param_->output_channel_ = out_tensor->shape()[3];
  return 0;
}

int ConvolutionDepthwiseCPUKernel::InferShape() {
  auto *input_tensor = inputs_.front();
  auto *bias_tensor = inputs_.at(1);
  auto *out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  auto in_shape = input_tensor->shape();
  int input_h = in_shape.at(1);
  int input_w = in_shape.at(2);
  int output_w = 0, output_h = 0;
  ConvInferShape(conv_param_, input_h, input_w, &output_h, &output_w);

  std::vector<int> out_shape {input_tensor->shape()};
  out_shape.at(1) = output_h;
  out_shape.at(2) = output_w;
  out_shape.at(3) = bias_tensor->ElementsNum();
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return 0;
}

int ConvolutionDepthwiseCPUKernel::ReSize() { return 0; }

int ConvolutionDepthwiseCPUKernel::Run() {
  if (conv_param_->input_channel_ != conv_param_->output_channel_) {
    printf("Only support input channel equals output channel.\n");
    return -1;
  }
  auto input_tensor = inputs_.at(0);
  auto input_addr = reinterpret_cast<float *>(input_tensor->Data());
  auto weight_tensor = inputs_.at(1);
  auto weight_addr = reinterpret_cast<float *>(weight_tensor->Data());
  float *bias_addr = nullptr;
  if (inputs_.size() == 3) {
    bias_addr = reinterpret_cast<float *>(inputs_.at(2)->Data());
  } else if (inputs_.size() == 2) {
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  DwConv(input_addr, weight_addr, bias_addr, output_addr, conv_param_);
  return 0;
}

static void InitConvDwParameter(ConvParameter *parameter, const lite::OpDef &opDef) {
  auto conv_attr = opDef.attr_as_DepthwiseConv2D();
  parameter->kernel_h_ = conv_attr->kernelH();
  parameter->kernel_w_ = conv_attr->kernelW();
  // todo format, group
  parameter->stride_h_ = conv_attr->strideH();
  parameter->stride_w_ = conv_attr->strideW();
//  parameter->pad_mode_ = conv_attr->padMode();
  // todo pad up, down , left, right
  parameter->pad_h_ = conv_attr->padUp();
  parameter->pad_w_ = conv_attr->padLeft();
  parameter->dilation_h_ = conv_attr->dilateH();
  parameter->dilation_w_ = conv_attr->dilateW();
//  parameter->act_type_ = conv_attr->activationType();
}

kernel::LiteKernelMod *CpuConvDwFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                  const std::vector<tensor::Tensor *> &outputs,
                                                  const lite::OpDef &opDef, const device::Context *ctx,
                                                  const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_DepthwiseConv2D);
  auto *parameter = new ConvParameter;
//  parameter->name = opDef.name()->str().data();
  InitConvDwParameter(parameter, opDef);
  auto *kernel = new ConvolutionDepthwiseCPUKernel(parameter);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }

  ret = kernel->Init(inputs, outputs);
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opDef.name()->str()
                  << ", type: " << lite::EnumNameOpT(opDef.attr_type());
  }
  return kernel;
}

REG_OP(kCPU, OpT_DepthwiseConv2D, CpuConvDwFp32KernelCreator)
}  // namespace mindspore::kernel
