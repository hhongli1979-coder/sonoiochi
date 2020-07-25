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
#include "src/backend/arm/fp32/convolution_winograd.h"
#include "src/backend/arm/fp32/deconvolution.h"
#include "src/backend/arm/fp32/convolution_1x1.h"
#include "src/backend/arm/fp32/convolution_3x3.h"
#include "src/backend/arm/fp32/convolution_depthwise.h"
#include "src/backend/arm/fp32/deconvolution_depthwise.h"
#ifdef ENABLE_FP16
#include "src/backend/arm/fp16/convolution_fp16.h"
#include "src/backend/arm/fp16/convolution_3x3_fp16.h"
#endif
#include "src/backend/arm/int8/deconvolution_int8.h"
#include "src/backend/arm/int8/convolution_int8.h"
#include "src/backend/arm/int8/convolution_3x3_int8.h"
#include "src/backend/arm/int8/convolution_depthwise_int8.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"
#include "include/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::ActivationType;
using mindspore::schema::PadMode;
using mindspore::schema::PrimitiveType_Conv2D;
using mindspore::schema::PrimitiveType_DeConv2D;
using mindspore::schema::PrimitiveType_DeDepthwiseConv2D;
using mindspore::schema::PrimitiveType_DepthwiseConv2D;

namespace mindspore::kernel {
int ConvolutionBaseCPUKernel::Init() {
  auto input = this->inputs_.front();
  auto output = this->outputs_.front();

  conv_param_->input_batch_ = input->Batch();
  conv_param_->input_h_ = input->Height();
  conv_param_->input_w_ = input->Width();
  conv_param_->input_channel_ = input->Channel();
  conv_param_->output_batch_ = output->Batch();
  conv_param_->output_h_ = output->Height();
  conv_param_->output_w_ = output->Width();
  conv_param_->output_channel_ = output->Channel();
  conv_param_->thread_num_ = ctx_->threadNum;
  return RET_OK;
}

int ConvolutionBaseCPUKernel::CheckLayout(tensor::Tensor *input_tensor) {
  auto data_type = input_tensor->data_type();
  auto input_format = input_tensor->GetFormat();
  schema::Format execute_format = schema::Format_NHWC4;
  convert_func_ = LayoutTransform(data_type, input_format, execute_format);
  if (convert_func_ == nullptr) {
    MS_LOG(ERROR) << "layout convert func is nullptr.";
    return RET_ERROR;
  }
  return RET_OK;
}

void InitQuantParam(ConvParameter *conv_param) {}

void CalculateOutActivationRange(uint8_t *out_min, uint8_t *out_max, ConvParameter *conv_param) {
  // todo
  auto minimum = std::numeric_limits<uint8_t>::min();
  auto maximum = std::numeric_limits<uint8_t>::max();

  conv_param->conv_quant_arg_.out_act_min_[0] = minimum;
  conv_param->conv_quant_arg_.out_act_max_[0] = maximum;
}

void CheckIfUseWinograd(bool *use_winograd, int *output_unit, ConvParameter *conv_param,
                        InputTransformUnitFunc input_trans_func, OutputTransformUnitFunc output_trans_func) {
  if (conv_param->kernel_w_ == conv_param->kernel_h_ && conv_param->dilation_h_ == 1 && conv_param->dilation_w_ == 1 &&
      conv_param->stride_h_ == 1 && conv_param->stride_w_ == 1) {
    *output_unit = SelectOutputUnit(conv_param);
    if (*output_unit > 1) {
      *use_winograd = true;
      int input_unit = conv_param->kernel_h_ + *output_unit - 1;
      input_trans_func = GetInputTransFunc(input_unit);
      if (input_trans_func == nullptr) {
        MS_LOG(INFO) << "No matching input trans func. Turn back to common conv.";
        *use_winograd = false;
      }
      output_trans_func = GetOutputTransFunc(input_unit, *output_unit);
      if (output_trans_func == nullptr) {
        MS_LOG(INFO) << "No matching output trans func. Turn back to common conv.";
        *use_winograd = false;
      }
    } else {
      *use_winograd = false;
    }
  } else {
    *use_winograd = false;
  }
}

kernel::LiteKernel *CpuConvFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const Context *ctx) {
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;
  conv_param->input_h_ = inputs.front()->Height();
  conv_param->input_w_ = inputs.front()->Width();
  conv_param->output_h_ = outputs.front()->Height();
  conv_param->output_w_ = outputs.front()->Width();
  bool use_winograd;
  int out_unit;
  InputTransformUnitFunc input_trans_func = nullptr;
  OutputTransformUnitFunc output_trans_func = nullptr;
  CheckIfUseWinograd(&use_winograd, &out_unit, conv_param, input_trans_func, output_trans_func);

  if (kernel_h == 1 && kernel_w == 1) {
    auto kernel = new (std::nothrow) Convolution1x1CPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  } else if (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
    auto kernel = new (std::nothrow) Convolution3x3CPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  } else if (use_winograd) {
    auto kernel = new (std::nothrow) ConvolutionWinogradCPUKernel(opParameter, inputs, outputs, ctx, out_unit);
    return kernel;
  } else {
    auto kernel = new (std::nothrow) ConvolutionCPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  }
}

#ifdef ENABLE_FP16
kernel::LiteKernel *CpuConvFp16KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const Context *ctx) {
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;

  if (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
    auto kernel = new (std::nothrow) Convolution3x3FP16CPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  } else {
    auto kernel = new (std::nothrow) ConvolutionFP16CPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  }
}
#endif

kernel::LiteKernel *CpuConvInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const Context *ctx) {
  auto conv_param = reinterpret_cast<ConvParameter *>(opParameter);
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int dilation_h = conv_param->dilation_h_;
  int dilation_w = conv_param->dilation_w_;

  if (kernel_h == 3 && kernel_w == 3 && stride_h == 1 && stride_w == 1 && dilation_h == 1 && dilation_w == 1) {
    auto kernel = new (std::nothrow) Convolution3x3Int8CPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  } else {
    auto kernel = new (std::nothrow) ConvolutionInt8CPUKernel(opParameter, inputs, outputs, ctx);
    return kernel;
  }
}

kernel::LiteKernel *CpuConvKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                         const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                         const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2D);
  auto input_tensor = inputs.at(kInputIndex);
  auto data_type = input_tensor->data_type();
  kernel::LiteKernel *kernel = nullptr;
  switch (data_type) {
    case kNumberTypeInt8:
      break;
    case kNumberTypeUInt8:
      kernel = CpuConvInt8KernelCreator(inputs, outputs, opParameter, ctx);
      break;
#ifdef ENABLE_FP16
    case kNumberTypeFloat16:
      kernel = CpuConvFp16KernelCreator(inputs, outputs, opParameter, ctx);
      break;
#endif
    case kNumberTypeFloat32:
      kernel = CpuConvFp32KernelCreator(inputs, outputs, opParameter, ctx);
      break;
    default:
      break;
  }

  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuConvDwFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const Context *ctx) {
  auto kernel = new (std::nothrow) ConvolutionDepthwiseCPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuConvDwInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const Context *ctx) {
  auto kernel = new (std::nothrow) ConvolutionDepthwiseInt8CPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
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
      kernel = CpuConvDwInt8KernelCreator(inputs, outputs, opParameter, ctx);
      break;
#ifdef ENABLE_FP16
    case kNumberTypeFloat16:
      break;
#endif
    case kNumberTypeFloat32:
      kernel = CpuConvDwFp32KernelCreator(inputs, outputs, opParameter, ctx);
      break;
    default:
      break;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpDeconvDwFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                                const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                                const lite::Context *ctx) {
  auto kernel = new (std::nothrow) DeconvolutionDepthwiseCPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuDeconvDwKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                             const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                             const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_DepthwiseConv2D);
  auto input_tensor = inputs.at(kInputIndex);
  auto data_type = input_tensor->data_type();
  kernel::LiteKernel *kernel = nullptr;
  switch (data_type) {
    case kNumberTypeFloat32:
      kernel = CpDeconvDwFp32KernelCreator(inputs, outputs, opParameter, ctx);
      break;
    default:
      break;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuDeConvFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx) {
  auto kernel = new (std::nothrow) DeConvolutionCPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuDeConvInt8KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                               const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                               const lite::Context *ctx) {
  auto kernel = new (std::nothrow) DeConvInt8CPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  return kernel;
}

kernel::LiteKernel *CpuDeConvKernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                           const std::vector<tensor::Tensor *> &outputs, OpParameter *opParameter,
                                           const lite::Context *ctx, const kernel::KernelKey &desc) {
  MS_ASSERT(opParameter != nullptr);
  MS_ASSERT(desc.type == schema::PrimitiveType_DeConv2D);
  auto input_tensor = inputs.at(kInputIndex);
  auto data_type = input_tensor->data_type();
  kernel::LiteKernel *kernel = nullptr;
  switch (data_type) {
    case kNumberTypeInt8:
      break;
    case kNumberTypeUInt8:
      kernel = CpuDeConvInt8KernelCreator(inputs, outputs, opParameter, ctx);
      break;
#ifdef ENABLE_FP16
    case kNumberTypeFloat16:
      break;
#endif
    case kNumberTypeFloat32:
      kernel = CpuDeConvFp32KernelCreator(inputs, outputs, opParameter, ctx);
      break;
    default:
      break;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr.";
    return nullptr;
  }
  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << opParameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(opParameter->type_));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, PrimitiveType_Conv2D, CpuConvKernelCreator)
REG_KERNEL(kCPU, PrimitiveType_DeConv2D, CpuDeConvKernelCreator)
REG_KERNEL(kCPU, PrimitiveType_DepthwiseConv2D, CpuConvDwKernelCreator)
REG_KERNEL(kCPU, PrimitiveType_DeDepthwiseConv2D, CpuDeconvDwKernelCreator)
}  // namespace mindspore::kernel
