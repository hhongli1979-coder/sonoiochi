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

#include "src/backend/arm/base/convolution_base.h"
#include "src/backend/arm/fp32/convolution.h"
#include "src/backend/arm/fp32/convolution_1x1.h"
#include "src/backend/arm/fp32/convolution_3x3.h"
#ifdef ENABLE_FP16
#include "src/backend/arm/fp16/convolution_fp16.h"
#include "src/backend/arm/fp16/convolution_3x3_fp16.h"
#endif
#include "src/backend/arm/int8/convolution_int8.h"
#include "src/backend/arm/int8/convolution_3x3_int8.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"

using mindspore::lite::KernelRegistrar;
using mindspore::schema::ActivationType;
using mindspore::schema::PadMode;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionBaseCPUKernel::Init() {
  thread_count_ = 1;
  conv_param_ = reinterpret_cast<ConvParameter *>(opParameter);
  conv_param_->input_batch_ = this->inputs_.front()->shape().at(kNHWC_N);
  conv_param_->input_h_ = this->inputs_.front()->shape().at(kNHWC_H);
  conv_param_->input_w_ = this->inputs_.front()->shape().at(kNHWC_W);
  conv_param_->input_channel_ = this->inputs_.front()->shape().at(kNHWC_C);
  conv_param_->output_batch_ = this->outputs_.front()->shape().at(kNHWC_N);
  conv_param_->output_h_ = this->outputs_.front()->shape().at(kNHWC_H);
  conv_param_->output_channel_ = this->inputs_.front()->shape().at(kNHWC_W);
  conv_param_->output_channel_ = this->inputs_.front()->shape().at(kNHWC_C);

  auto input_tensor = inputs_.at(kInputIndex);
  auto ret = CheckLayout(input_tensor);
  if (ret != 0) {
    MS_LOG(ERROR) << "Check layout failed.";
    return -1;
  }
  return 0;
}

int ConvolutionBaseCPUKernel::InferShape() {
  if (kInputSize1 != this->inputs_.size() && kInputSize2 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two or three inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *input_tensor = inputs_.front();
  auto *weight_tensor = inputs_.at(kWeightIndex);
  auto *out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  auto in_shape = input_tensor->shape();
  int input_h = in_shape.at(kNHWC_H);
  int input_w = in_shape.at(kNHWC_W);
  int output_w = 0, output_h = 0;

  ConvInferShape((ConvParameter *)opParameter, input_h, input_w, &output_h, &output_w);

  std::vector<int> out_shape{input_tensor->shape()};
  out_shape.at(kNHWC_H) = output_h;
  out_shape.at(kNHWC_W) = output_w;
  out_shape.at(kNHWC_C) = weight_tensor->shape()[kNHWC_N];
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  conv_param->output_h_ = output_h;
  conv_param->output_w_ = output_w;
  return 0;
}

int ConvolutionBaseCPUKernel::CheckLayout(tensor::Tensor *input_tensor) {
  // input format should be NHWC, if not, transpose it.
  // todo
  int in_batch = conv_param_->input_batch_;
  int in_h = conv_param_->input_h_;
  int in_w = conv_param_->input_w_;
  int in_channel = conv_param_->input_channel_;
  auto ori_input = input_tensor->Data();
  auto data_type = input_tensor->data_type();
  auto input_format = input_tensor->GetFormat();
  // input format must be NHWC or NCHW or NC4HW4
  MS_ASSERT(input_format == schema::Format_NHWC || input_format == schema::Format_NC4HW4 ||
            input_format == schema::Format_NCHW);

  FormatConvertOption option;
  if (input_format == schema::Format_NCHW) {
    option = NCHWToNHWC4;
  } else if (input_format == schema::Format_NC4HW4) {
    option = NC4HW4ToNHWC4;
  } else {
    option = NHWCToNHWC4;
  }
  input_tensor->SetFormat(schema::Format_NHWC);
  convert_func_ = LayoutTransform(data_type, option, ori_input, nhwc4_input_, in_batch, in_h * in_w, in_channel);
  if (convert_func_ == nullptr) {
    MS_LOG(ERROR) << "layout convert func is nullptr.";
    return -1;
  }
  return 0;
}

void InitConvParam(ConvParameter *conv_param) {
  // assume format NHWC
  // todo
  // set quant param if data type is int8
  InitQuantParam(conv_param);
  uint8_t out_min = 0, out_max = 0;
  CalculateOutActivationRange(out_min, out_max, conv_param);
}

void InitQuantParam(ConvParameter *conv_param) {}

void ConvInferShape(ConvParameter *param, int input_h, int input_w, int *output_h, int *output_w) {
  int kernel_w = param->kernel_w_;
  int kernel_h = param->kernel_h_;
  int stride_w = param->stride_w_;
  int stride_h = param->stride_h_;
  int dilate_w = param->dilation_w_;
  int dilate_h = param->dilation_h_;
  int pad_w = param->pad_w_;
  int pad_h = param->pad_h_;

  if (param->pad_mode_ == PADMODE_SAME) {
    *output_w = ceil((float)input_w / (float)stride_w);
    *output_h = ceil((float)(float)input_h / (float)stride_h);
    param->pad_w_ = ((*output_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - input_w) / 2;
    param->pad_h_ = ((*output_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - input_h) / 2;
  } else {
    *output_w = ceil(((float)input_w + pad_w + pad_w - ((float)kernel_w - 1) * (float)dilate_w) / (float)stride_w);
    *output_h = ceil(((float)input_h + pad_h + pad_h - ((float)kernel_h - 1) * (float)dilate_h) / (float)stride_h);
  }
}

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param) {
  // todo
  auto minimum = std::numeric_limits<uint8_t>::min();
  auto maximum = std::numeric_limits<uint8_t>::max();

  auto act_type = conv_param->act_type_;
  ActivationType lite_act_type;
  if (act_type == ACTIVATION_RELU) {
  }
  conv_param->quant_arg_.out_act_min_ = minimum;
  conv_param->quant_arg_.out_act_max_ = maximum;
}

kernel::LiteKernel *CpuConvFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter) {
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  // todo other conv type
  if (kernel_h == 1 && kernel_w == 1) {
    auto kernel = new (std::nothrow) Convolution1x1CPUKernel(opParameter, inputs, outputs);
    return kernel;
  } else if (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
    auto kernel = new (std::nothrow) Convolution3x3CPUKernel(opParameter, inputs, outputs);
    return kernel;
  } else {
    auto kernel = new (std::nothrow) ConvolutionCPUKernel(opParameter, inputs, outputs);
    return kernel;
  }
}

#ifdef ENABLE_FP16
kernel::LiteKernel *CpuConvFp16KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter) {
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  // todo other conv type
  if (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
    auto kernel = new (std::nothrow) Convolution3x3FP16CPUKernel(opParameter, inputs, outputs);
    return kernel;
  } else {
    auto kernel = new (std::nothrow) ConvolutionFP16CPUKernel(opParameter, inputs, outputs);
    return kernel;
  }
}
#endif

kernel::LiteKernel *CpuConvInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter) {
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  // todo other conv type
  if (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
    auto kernel = new (std::nothrow) Convolution3x3Int8CPUKernel(opParameter, inputs, outputs);
    return kernel;
  } else {
    auto kernel = new (std::nothrow) ConvolutionInt8CPUKernel(opParameter, inputs, outputs);
    return kernel;
  }
}

kernel::LiteKernel *CpuConvKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                         const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                         const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  auto input_tensor = inputs.at(kInputIndex);
  // todo quant conv
  auto data_type = input_tensor->data_type();
  kernel::LiteKernel *kernel = nullptr;
  switch (data_type) {
    case kNumberTypeInt8:
      break;
    case kNumberTypeUInt8:
      kernel = CpuConvInt8KernelCreator(inputs, outputs, opParameter);
      break;
#ifdef ENABLE_FP16
    case kNumberTypeFloat16:
      kernel = CpuConvFp16KernelCreator(inputs, outputs, opParameter);
      break;
#endif
    case kNumberTypeFloat32:
      kernel = CpuConvFp32KernelCreator(inputs, outputs, opParameter);
      break;
    default:
      break;
  }

  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Conv2D, CpuConvKernelCreator)
}  // namespace mindspore::kernel
