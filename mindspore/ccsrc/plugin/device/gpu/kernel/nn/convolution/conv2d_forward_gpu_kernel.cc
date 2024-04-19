/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/convolution/conv2d_forward_gpu_kernel.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/pad_impl.cuh"
#include "ops/ops_func_impl/conv_2d.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace kernel {
using KernelRunFunc = Conv2dFwdGpuKernelMod::KernelRunFunc;
const std::vector<std::pair<KernelAttr, KernelRunFunc>> &Conv2dFwdGpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, KernelRunFunc>> func_list = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOptionalInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     &Conv2dFwdGpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddOptionalInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeTuple, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16),
     &Conv2dFwdGpuKernelMod::LaunchKernel<half>}};
  return func_list;
}

bool Conv2dFwdGpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &workspace,
                                   const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  stream_ptr_ = stream_ptr;
  return kernel_func_(this, inputs, workspace, outputs);
}

bool Conv2dFwdGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &outputs) {
  if (!MatchKernelFunc(kernel_name_, inputs, outputs)) {
    return false;
  }

  return true;
}

int Conv2dFwdGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  if (int ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  auto input_shape = inputs[0]->GetDeviceShapeVector();
  auto filter_shape = inputs[kIndex1]->GetDeviceShapeVector();
  auto output_shape = outputs[0]->GetDeviceShapeVector();
  if (!CheckTensorSize({input_shape, filter_shape, output_shape})) {
    return KRET_RESIZE_FAILED;
  }

  InitialConvFwdInfo(primitive_, &conv_args_, inputs);
  auto pad_mode = ops::PadModeStringToInt(conv_args_.pad_mode);
  auto convert_data_format = [](const std::string &data_format) -> Format {
    if (data_format == kOpFormat_NCHW) {
      return Format::NCHW;
    } else if (data_format == kOpFormat_NHWC) {
      return Format::NHWC;

    } else {
      MS_LOG(EXCEPTION) << "data_format is invalid, data_format:" << data_format;
    }
  };
  std::vector<int> stride = {conv_args_.stride[kIndex2], conv_args_.stride[kIndex3]};
  std::vector<int> dilation = {conv_args_.dilation[kIndex2], conv_args_.dilation[kIndex3]};

  const auto &kernel_size = inputs[kIndex4]->GetValueWithCheck<std::vector<int64_t>>();
  if (kernel_size.size() != kConv2dDimSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'kernel_size' must be 2, but got "
                      << kernel_size.size();
  }

  const auto &padding = inputs[kIndex7]->GetValueWithCheck<std::vector<int64_t>>();
  if (padding.size() != kConv2dInputDimSize) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the length of 'pad' must be 4, but got " << padding.size();
  }

  std::vector<int> padding_vec;
  std::transform(padding.begin(), padding.end(), std::back_inserter(padding_vec),
                 [](const int64_t &value) { return static_cast<int>(value); });
  conv_args_.pad_list = ops::GetConv2DPadList(input_shape, kernel_size, stride, dilation, padding_vec, pad_mode,
                                              convert_data_format(conv_args_.data_format_attr));
  if (!conv_kernel_ptr) {
    SetConvolutionInChannel(&conv_args_, input_shape);
    auto conv_kernel_type = SelectConvolutionGpuKernel(conv_args_);
    conv_kernel_ptr =
      ConvolutionGpuKernelFactory::CreateConvolutionGpuKernel(conv_args_, conv_kernel_type, ConvType::kForward);

    InitResource();
  }
  ResetResource();

  conv_kernel_ptr->InitialKernel(&conv_args_, input_shape, filter_shape, output_shape, &input_size_list_,
                                 &output_size_list_, &workspace_size_list_);
  ResizeBiasInfo(inputs, outputs);
  return KRET_OK;
}

void Conv2dFwdGpuKernelMod::ResizeBiasInfo(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &outputs) {
  auto bias_type = inputs[kIndex2]->GetType();
  if (bias_type->isa<TypeNone>()) {
    with_bias_ = false;
    return;
  }

  std::vector<KernelTensor *> bias_inputs = {outputs[0], inputs[kIndex2], inputs[kIndex11]};
  std::vector<KernelTensor *> bias_outputs = {outputs[0]};

  if (bias_add_kernel_ptr == nullptr) {
    bias_add_kernel_ptr = std::make_shared<BiasAddGpuKernelMod>();
    bias_add_kernel_ptr->Init(bias_inputs, bias_outputs);
  }

  bias_add_kernel_ptr->Resize(bias_inputs, bias_outputs);
  (void)workspace_size_list_.emplace_back(output_size_list_[0]);
  with_bias_ = true;
}

template <typename T>
bool Conv2dFwdGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                         const std::vector<KernelTensor *> &workspace,
                                         const std::vector<KernelTensor *> &outputs) {
  T *input_addr = GetDeviceAddress<T>(inputs, 0);
  T *filter_addr = GetDeviceAddress<T>(inputs, 1);
  T *conv_output_addr = nullptr;
  if (with_bias_) {
    if (workspace.empty()) {
      MS_LOG(EXCEPTION) << "Conv2d with bias, but workspace is empty, pls check first.";
    }
    conv_output_addr = GetDeviceAddress<T>(workspace, workspace.size() - 1);
  } else {
    conv_output_addr = GetDeviceAddress<T>(outputs, 0);
  }

  auto conv_ret =
    conv_kernel_ptr->LaunchKernel<T>(conv_args_, input_addr, filter_addr, conv_output_addr, workspace, stream_ptr_);
  if (!conv_ret) {
    MS_LOG(EXCEPTION) << "conv_kernel_ptr launch kernel failed.";
  }

  if (with_bias_) {
    MS_EXCEPTION_IF_NULL(bias_add_kernel_ptr);
    std::vector<KernelTensor *> bias_inputs = {workspace.back(), inputs[kIndex2], inputs[kIndex11]};
    std::vector<KernelTensor *> bias_outputs = {outputs[0]};
    return bias_add_kernel_ptr->Launch(bias_inputs, {}, bias_outputs, stream_ptr_);
  }
  return conv_ret;
}

void Conv2dFwdGpuKernelMod::InitResource() {
  if (conv_kernel_ptr) {
    conv_kernel_ptr->InitResource();
  }
}

void Conv2dFwdGpuKernelMod::DestroyResource() noexcept {
  if (conv_kernel_ptr) {
    conv_kernel_ptr->DestroyResource();
  }
}

void Conv2dFwdGpuKernelMod::ResetResource() noexcept {
  if (conv_kernel_ptr) {
    conv_kernel_ptr->ResetResource(&conv_args_, &input_size_list_, &output_size_list_, &workspace_size_list_);
  }
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, Conv2D, Conv2dFwdGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
