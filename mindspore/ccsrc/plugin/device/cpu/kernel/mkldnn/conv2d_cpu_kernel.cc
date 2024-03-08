/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/mkldnn/conv2d_cpu_kernel.h"
#include <map>
#include <string>
#include <algorithm>

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kConvInputsNum = 12;
constexpr size_t kConvOutputsNum = 1;
}  // namespace

bool Conv2dCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  bool is_match = MatchKernelAttr(kernel_attr, GetOpSupport()).first;
  if (!is_match) {
    MS_LOG(EXCEPTION) << kernel_name_ << " does not support this kernel data type: " << kernel_attr;
  }

  return true;
}

int Conv2dCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  auto ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  auto src_shape = inputs[kIndex0]->GetDeviceShapeVector();
  auto weight_shape = inputs[kIndex1]->GetDeviceShapeVector();
  auto dst_shape = outputs[kIndex0]->GetDeviceShapeVector();
  auto pad_mode = static_cast<mindspore::PadMode>(inputs[kIndex6]->GetValueWithCheck<int64_t>());
  auto group = inputs[kIndex10]->GetValueWithCheck<int64_t>();
  auto format = static_cast<mindspore::Format>(inputs[kIndex11]->GetValueWithCheck<int64_t>());
  auto src_dim = src_shape.size();
  if (src_dim != weight_shape.size()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the rank of input must be euqal to weight's, but got input shape: " << src_shape
                      << ", weight shape: " << weight_shape;
  }
  if (src_dim == SHAPE_4D && format != mindspore::Format::NCHW) {
    MS_LOG(ERROR) << kernel_name_ << " only supports 4D input with format NCHW, but got format " << format;
    return KRET_RESIZE_FAILED;
  }
  if (src_dim == SHAPE_5D && format != mindspore::Format::NCDHW) {
    MS_LOG(ERROR) << kernel_name_ << " only supports 5D input with format NCDHW, but got format " << format;
    return KRET_RESIZE_FAILED;
  }
  dnnl::memory::dims kernel_size(weight_shape.begin() + NC_LEN, weight_shape.end());
  if (group > 1) {
    if (src_shape[1] % group != 0) {
      MS_LOG(ERROR) << kernel_name_ << " requires channels must be divided by group, src_shape:" << src_shape
                    << ", group:" << group;
      return KRET_RESIZE_FAILED;
    }
    (void)weight_shape.insert(weight_shape.begin(), group);
    weight_shape[1] = weight_shape[1] / group;
  }

  const dnnl::memory::desc src_desc = GetDefaultMemDesc(src_shape);
  const dnnl::memory::desc weights_desc = GetDefaultMemDesc(weight_shape);
  const dnnl::memory::desc dst_desc = GetDefaultMemDesc(dst_shape);
  const auto &pad_v = inputs[kIndex7]->GetValueWithCheck<std::vector<int64_t>>();
  const auto &strides_v = inputs[kIndex8]->GetValueWithCheck<std::vector<int64_t>>();
  const auto &dilation_v = inputs[kIndex9]->GetValueWithCheck<std::vector<int64_t>>();
  if (strides_v.size() != src_dim - NC_LEN) {
    MS_LOG(ERROR) << kernel_name_ << "requires strides must be " << src_dim - NC_LEN << "D, but got "
                  << strides_v.size() << "D!";
    return KRET_RESIZE_FAILED;
  }
  if (dilation_v.size() != src_dim - NC_LEN) {
    MS_LOG(ERROR) << kernel_name_ << " requires dilation must be " << src_dim - NC_LEN << "D, but got "
                  << dilation_v.size() << "D!";
    return KRET_RESIZE_FAILED;
  }
  const dnnl::memory::dims strides(strides_v.begin(), strides_v.end());
  const dnnl::memory::dims dilation(dilation_v.begin(), dilation_v.end());
  dnnl::memory::dims dilates;
  dnnl::memory::dims padding_l;
  dnnl::memory::dims padding_r;
  (void)std::transform(dilation.begin(), dilation.end(), std::back_inserter(dilates),
                       [](const int64_t &value) { return value - 1; });
  PaddingInfo padding_info{pad_mode, kernel_size, strides, dilation, &padding_l, &padding_r};
  GetPadding(src_shape, padding_info, pad_v);

  const auto desc = CreateDesc<dnnl::convolution_forward::desc>(
    dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_auto, src_desc, weights_desc, dst_desc, strides,
    dilates, padding_l, padding_r);
  const auto prim_desc = CreateDesc<dnnl::convolution_forward::primitive_desc>(desc, engine_);
  primitive_ = CreatePrimitive<dnnl::convolution_forward>(prim_desc);
  AddArgument(DNNL_ARG_SRC, src_desc);
  AddArgument(DNNL_ARG_WEIGHTS, weights_desc);
  AddArgument(DNNL_ARG_DST, dst_desc);

  ResizeBiasInfo(inputs, outputs);

  return KRET_OK;
}

void Conv2dCpuKernelMod::ResizeBiasInfo(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  auto bias_type = inputs[kIndex2]->GetType();
  if (bias_type->isa<TypeNone>()) {
    with_bias_ = false;
    return;
  }

  std::vector<KernelTensor *> bias_inputs = {outputs[0], inputs[kIndex2], inputs[kIndex11]};
  std::vector<KernelTensor *> bias_outputs = {outputs[0]};

  if (bias_add_kernel_ptr == nullptr) {
    bias_add_kernel_ptr = std::make_shared<BiasAddCpuKernelMod>();
    bias_add_kernel_ptr->Init(bias_inputs, bias_outputs);
  }

  bias_add_kernel_ptr->Resize(bias_inputs, bias_outputs);
  (void)workspace_size_list_.emplace_back(output_size_list_[0]);
  with_bias_ = true;
}

bool Conv2dCpuKernelMod::Launch(const std::vector<kernel::KernelTensor *> &inputs,
                                const std::vector<kernel::KernelTensor *> &workspaces,
                                const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kConvInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kConvOutputsNum, kernel_name_);
  SetArgumentHandle(DNNL_ARG_SRC, inputs[0]->device_ptr());
  SetArgumentHandle(DNNL_ARG_WEIGHTS, inputs[1]->device_ptr());
  if (with_bias_) {
    SetArgumentHandle(DNNL_ARG_DST, workspaces[0]->device_ptr());
  } else {
    SetArgumentHandle(DNNL_ARG_DST, outputs[0]->device_ptr());
  }
  ExecutePrimitive();

  if (with_bias_) {
    MS_EXCEPTION_IF_NULL(bias_add_kernel_ptr);
    std::vector<KernelTensor *> bias_inputs = {workspaces[0], inputs[kIndex2], inputs[kIndex11]};
    std::vector<KernelTensor *> bias_outputs = {outputs[0]};
    return bias_add_kernel_ptr->Launch(bias_inputs, {}, bias_outputs);
  }

  return true;
}

std::vector<KernelAttr> Conv2dCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {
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
       .AddOutputAttr(kNumberTypeFloat32)},
  };
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Conv2D, Conv2dCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
