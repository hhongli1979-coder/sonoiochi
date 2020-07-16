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
#include "src/backend/arm/fp32/convolution_depthwise.h"
#ifdef ENABLE_FP16
#include "src/backend/arm/fp16/convolution_fp16.h"
#include "src/backend/arm/fp16/convolution_3x3_fp16.h"
#endif
#include "src/backend/arm/int8/convolution_int8.h"
#include "src/backend/arm/int8/convolution_3x3_int8.h"
#include "src/backend/arm/int8/convolution_depthwise_int8.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"

using mindspore::lite::KernelRegistrar;
using mindspore::schema::ActivationType;
using mindspore::schema::PadMode;
using mindspore::schema::PrimitiveType_Conv2D;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;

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
  conv_param_->output_w_ = this->inputs_.front()->shape().at(kNHWC_W);
  conv_param_->output_channel_ = this->inputs_.at(kWeightIndex)->shape().at(kNHWC_N);

  auto input_tensor = inputs_.at(kInputIndex);
  auto ret = CheckLayout(input_tensor);
  if (ret != 0) {
    MS_LOG(ERROR) << "Check layout failed.";
    return -1;
  }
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

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param) {
  // todo
  auto minimum = std::numeric_limits<uint8_t>::min();
  auto maximum = std::numeric_limits<uint8_t>::max();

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
  if (ret != 0) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuConvDwFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter) {
  auto kernel = new (std::nothrow) ConvolutionDepthwiseCPUKernel(opParameter, inputs, outputs);
  return kernel;
}

kernel::LiteKernel *CpuConvDwInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter) {
  auto kernel = new (std::nothrow) ConvolutionDepthwiseInt8CPUKernel(opParameter, inputs, outputs);
  return kernel;
}

kernel::LiteKernel *CpuConvDwKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                           const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                           const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_DepthwiseConv2D);
  auto input_tensor = inputs.at(kInputIndex);
  auto data_type = input_tensor->data_type();
  kernel::LiteKernel *kernel = nullptr;
  switch (data_type) {
    case kNumberTypeInt8:
      break;
    case kNumberTypeUInt8:
      kernel = CpuConvDwInt8KernelCreator(inputs, outputs, opParameter);
      break;
#ifdef ENABLE_FP16
    case kNumberTypeFloat16:
      break;
#endif
    case kNumberTypeFloat32:
      kernel = CpuConvDwFp32KernelCreator(inputs, outputs, opParameter);
      break;
    default:
      break;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != 0) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Conv2D, CpuConvKernelCreator)
REG_KERNEL(kCPU, PrimitiveType_DepthwiseConv2D, CpuConvDwKernelCreator)
}  // namespace mindspore::kernel
