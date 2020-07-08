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
#include "schema/anf_ir_generated.h"
#include "src/kernel_registry.h"
#include "src/backend/arm/base/convolution_common.h"

using mindspore::kernel::OP_ARCH::kCPU;
using mindspore::lite::OpRegistrar;
<<<<<<< HEAD
using mindspore::schema::PrimitiveType_Conv2D;
=======
using mindspore::schema::Primitive_Conv2D;
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b

namespace mindspore::kernel {
void ConvolutionCPUKernel::Init(const lite::Primitive *primitive) {
  this->conv_param_ = new ConvParameter;
  auto *conv_primitive = static_cast<const schema::Conv2D *>(primitive->Value());
  conv_param_->kernel_h_ = conv_primitive->kernelH();
  conv_param_->kernel_w_ = conv_primitive->kernelW();
  // todo format, group
  conv_param_->stride_h_ = conv_primitive->strideH();
  conv_param_->stride_w_ = conv_primitive->strideW();
  std::string pad_same = "pad_same";
  std::string pad_valid = "pad_valid";
  std::string pad_caffe = "pad_caffe";
  auto pad_mode = conv_primitive->padMode();
  switch (pad_mode) {
    case schema::PadMode_NOTSET:
      break;
    case schema::PadMode_SAME:
      memcpy(conv_param_->pad_mode_, pad_same.c_str(), (pad_same.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_VALID:
      memcpy(conv_param_->pad_mode_, pad_valid.c_str(), (pad_valid.length() + 1) * sizeof(char));
      break;
    case schema::PadMode_CAFFE:
      memcpy(conv_param_->pad_mode_, pad_caffe.c_str(), (pad_caffe.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  // todo pad up, down , left, right
  conv_param_->pad_h_ = conv_primitive->padUp();
  conv_param_->pad_w_ = conv_primitive->padLeft();
  conv_param_->dilation_h_ = conv_primitive->dilateH();
  conv_param_->dilation_w_ = conv_primitive->dilateW();
  std::string no_act = "no_act";
  std::string relu = "relu";
  std::string sigmoid = "sigmoid";
  std::string relu6 = "relu6";
  std::string elu = "elu";
  std::string leaky_relu = "leaky_relu";
  std::string abs = "abs";
  std::string relu1 = "relu1";
  std::string softsign = "softsign";
  std::string softplus = "softplus";
  std::string tanh = "tanh";
  std::string selu = "selu";
  std::string hswish = "hswish";
  std::string hsigmoid = "hsigmoid";
  std::string thresholdrelu = "thresholdrelu";
  std::string linear = "linear";
  std::string unknown = "unknown";
  auto act_type = conv_primitive->activationType();
  switch (act_type) {
    case schema::ActivationType_NO_ACTIVATION:
      memcpy(conv_param_->act_type_, no_act.c_str(), (no_act.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU:
      memcpy(conv_param_->act_type_, relu.c_str(), (relu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SIGMOID:
      memcpy(conv_param_->act_type_, sigmoid.c_str(), (sigmoid.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU6:
      memcpy(conv_param_->act_type_, relu6.c_str(), (relu6.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_ELU:
      memcpy(conv_param_->act_type_, elu.c_str(), (elu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_LEAKY_RELU:
      memcpy(conv_param_->act_type_, leaky_relu.c_str(), (leaky_relu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_ABS:
      memcpy(conv_param_->act_type_, abs.c_str(), (abs.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_RELU1:
      memcpy(conv_param_->act_type_, relu1.c_str(), (relu1.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SOFTSIGN:
      memcpy(conv_param_->act_type_, softsign.c_str(), (softsign.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SOFTPLUS:
      memcpy(conv_param_->act_type_, softplus.c_str(), (softplus.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_TANH:
      memcpy(conv_param_->act_type_, tanh.c_str(), (tanh.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_SELU:
      memcpy(conv_param_->act_type_, selu.c_str(), (selu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_HSWISH:
      memcpy(conv_param_->act_type_, hswish.c_str(), (hswish.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_HSIGMOID:
      memcpy(conv_param_->act_type_, hsigmoid.c_str(), (hsigmoid.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_THRESHOLDRELU:
      memcpy(conv_param_->act_type_, thresholdrelu.c_str(), (thresholdrelu.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_LINEAR:
      memcpy(conv_param_->act_type_, linear.c_str(), (linear.length() + 1) * sizeof(char));
      break;
    case schema::ActivationType_UNKNOW:
      memcpy(conv_param_->act_type_, unknown.c_str(), (unknown.length() + 1) * sizeof(char));
      break;
    default:
      break;
  }
  conv_param_->output_batch_ = this->outputs_.front()->shape().at(0);
  conv_param_->input_batch_ = this->inputs_.front()->shape().at(0);
  conv_param_->input_h_ = this->inputs_.front()->shape().at(1);
  conv_param_->input_w_ = this->inputs_.front()->shape().at(2);
  conv_param_->input_channel_ = this->inputs_.front()->shape().at(3);
  conv_param_->output_channel_ = this->inputs_.at(1)->shape().at(0);
  InitQuantConvParam(conv_param_);

  auto origin_weight = reinterpret_cast<float *>(inputs_.at(1)->Data());
  packed_weight_ = new Packed;
<<<<<<< HEAD
  PackWeightFp32(origin_weight, (ConvParameter *)opParameter, packed_weight_);
  return 0;
=======
  PackWeight(origin_weight, this->conv_param_, packed_weight_);
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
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
  auto *weight_tensor = inputs_.at(1);
  auto *out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  auto in_shape = input_tensor->shape();
  int input_h = in_shape.at(1);
  int input_w = in_shape.at(2);
  int output_w = 0, output_h = 0;

  ConvInferShape(conv_param_, input_h, input_w, &output_h, &output_w);

  std::vector<int> out_shape{input_tensor->shape()};
  out_shape.at(1) = output_h;
  out_shape.at(2) = output_w;
  out_shape.at(3) = weight_tensor->shape()[0];
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  conv_param_->output_h_ = output_h;
  conv_param_->output_w_ = output_w;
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
    size_t bias_size = conv_param_->output_channel_ * sizeof(float);
    auto zero_bias = static_cast<float *>(malloc(bias_size));
    memset(zero_bias, 0, bias_size);
    bias_addr = zero_bias;
  } else {
    MS_LOG(ERROR) << "inputs size should be 2 or 3.";
  }
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

<<<<<<< HEAD
  ConvFp32(input_addr, packed_weight_, bias_addr, output_addr, ((ConvParameter *)opParameter));
=======
  Conv(input_addr, packed_weight_, bias_addr, output_addr, conv_param_);
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  std::cout << "run succ" << std::endl;
  return 0;
}

kernel::LiteKernel *CpuConvFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
<<<<<<< HEAD
                                             const std::vector<tensor::Tensor *> &outputs,
                                             OpParameter *opParameter, const lite::Context *ctx,
                                             const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  //  parameter->name = opDef.name()->str().data();
  //  parameter->type = opDef.attr_type();
  auto *kernel = new ConvolutionCPUKernel((OpParameter *)opParameter, inputs, outputs);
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
=======
                                                const std::vector<tensor::Tensor *> &outputs,
                                                const lite::Primitive *primitive, const lite::Context *ctx,
                                                const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schemaPrimitive_Conv2D);
  auto *kernel = new ConvolutionCPUKernel(primitive, inputs, outputs);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed";
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  }
  return kernel;
}

<<<<<<< HEAD
REG_OP(kCPU, PrimitiveType_Conv2D, CpuConvFp32KernelCreator)
=======
REG_OP(kCPU, Primitive_Conv2D, CpuConvFp32KernelCreator)
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
}  // namespace mindspore::kernel
