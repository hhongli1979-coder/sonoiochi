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

#include "kernel/cpu/arm/fp32/convolution.h"
#include "tools/lite/schema/ms_generated.h"
#include "device/cpu/arm/op_registry.h"

using mindspore::device::OpRegistrar;
using mindspore::kernel::OP_ARCH::kCPU;
// using mindspore::device::REG_OP;
using mindspore::lite::OpT_Conv2D;

namespace mindspore::kernel {
void ConvolutionCPUKernel::InitKernel(const CNodePtr &kernel_node, MsContext ctx) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  InitConvParam(kernel_node, conv_param_);
  PackWeight(weight_data, conv_param_, packed_weight_);
}

int ConvolutionCPUKernel::Init(const std::vector<tensor::Tensor *> &inputs,
                               const std::vector<tensor::Tensor *> &outputs) {
  for (auto *tensor : inputs) {
    auto *data = tensor->Data();
    if (nullptr != data) {
      auto ret = tensor->MallocData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Malloc tensor data failed: " << ret;
        return ret;
      }
      (void)memcpy(tensor->Data(), data, tensor->Size());
      // do not free data, free by tensorDef
    }
    this->inputs_.emplace_back(tensor);
  }
  for (auto *tensor : outputs) {
    this->outputs_.emplace_back(tensor);
  }
  return 0;
}

int ConvolutionCPUKernel::InferShape() {
  if (2 != this->inputs_.size() && 3 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two or three inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *input_tensor = inputs_.front();
  auto *bias_tensor = inputs_.at(1);
  auto *outTensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(outTensor != nullptr);

  int input_w = ((ConvParameter *)opParameter)->input_w_;
  int input_h = ((ConvParameter *)opParameter)->input_h_;
  int kernel_w = ((ConvParameter *)opParameter)->kernel_w_;
  int kernel_h = ((ConvParameter *)opParameter)->kernel_h_;
  int stride_w = ((ConvParameter *)opParameter)->stride_w_;
  int stride_h = ((ConvParameter *)opParameter)->stride_h_;
  int dilate_w = ((ConvParameter *)opParameter)->dilation_w_;
  int dilate_h = ((ConvParameter *)opParameter)->dilation_h_;
  int output_w = 0, output_h = 0;
  int pad_w = 0, pad_h = 0;

  if (((ConvParameter *)opParameter)->pad_mode_ == lite::PadMode_SAME) {
    output_w = ceil(input_w / stride_w);
    output_h = ceil(input_h / stride_h);
    ((ConvParameter *)opParameter)->pad_w_ = ((output_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - input_w) / 2;
    ((ConvParameter *)opParameter)->pad_h_ = ((output_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - input_h) / 2;
  } else {
    output_w = ceil((input_w + pad_w + pad_w - (kernel_w - 1) * dilate_w) / stride_w);
    output_h = ceil((input_h + pad_h + pad_h - (kernel_h - 1) * dilate_h) / stride_h);
  }

  std::vector<int> out_shape {input_tensor->shape()};
  out_shape.at(1) = output_h;
  out_shape.at(2) = output_w;
  out_shape.at(3) = bias_tensor->ElementsNum();
  outTensor->set_shape(out_shape);
  outTensor->set_data_type(input_tensor->data_type());
  return 0;
}

int ConvolutionCPUKernel::ReSize() { return 0; }

int ConvolutionCPUKernel::Run() {
  auto input_tensor = inputs_.at(0);
  auto input_addr = reinterpret_cast<float *>(input_tensor->Data());
  float *bias_addr = nullptr;
  if (inputs_.size() == 3) {
    bias_addr = reinterpret_cast<float *>(inputs_.at(2)->Data());
  } else if (inputs_.size() == 2) {
    size_t bias_size = ((ConvParameter *)opParameter)->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_LOG(ERROR) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  Conv(input_addr, packed_weight_, bias_addr, output_addr, ((ConvParameter *)opParameter));
  return 0;
}

kernel::LiteKernelMod *CpuConvFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs, const lite::OpDef &opDef,
                                                const device::Context *ctx, const kernel::KernelDesc &desc) {
  MS_ASSERT(desc.type == lite::OpT_Conv2D);
  auto *parameter = new ConvParameter;
  parameter->name = opDef.name()->str().data();
  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionCPUKernel(parameter);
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

REG_OP(kCPU, OpT_Conv2D, CpuConvFp32KernelCreator)
}  // namespace mindspore::kernel
