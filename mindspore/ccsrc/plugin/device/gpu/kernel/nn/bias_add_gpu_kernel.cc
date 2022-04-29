/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/nn/bias_add_gpu_kernel.h"

namespace mindspore {
namespace kernel {
std::vector<std::pair<KernelAttr, BiasAddGpuKernelMod::bias_add_func>> BiasAddGpuKernelMod::kernel_attr_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &BiasAddGpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &BiasAddGpuKernelMod::LaunchKernel<half>}};
bool BiasAddGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                               const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    return false;
  }
  if (!CreateResource()) {
    return false;
  }
  kernel_func_ = kernel_attr_[index].second;
  auto bias_add_ptr = std::dynamic_pointer_cast<ops::BiasAdd>(base_operator);
  format_ = bias_add_ptr->get_format();
  if (format_ != static_cast<int64_t>(mindspore::Format::NHWC) &&
      format_ != static_cast<int64_t>(mindspore::Format::NCHW) &&
      format_ != static_cast<int64_t>(mindspore::Format::NCDHW)) {
    MS_LOG(ERROR) << "data format value " << format_ << " is invalid, only support NCHW, NHWC and NCDHW";
    return false;
  }

  is_input_dynamic_shape_ = false;
  for (const auto &input : inputs) {
    auto input_shape = input->GetShapeVector();
    if (std::any_of(input_shape.begin(), input_shape.end(), [](int64_t dim) { return dim < 0; })) {
      is_input_dynamic_shape_ = true;
      break;
    }
  }
  return true;
}

bool BiasAddGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                 const std::vector<KernelTensorPtr> &outputs,
                                 const std::map<uint32_t, tensor::TensorPtr> &others) {

  if (is_input_dynamic_shape_) {
    return false;
  }
  Reset();
  if (!GetCudnnDataType(TypeIdLabel(inputs[0]->GetDtype()), &cudnn_data_type_)) {
    return false;
  }
  auto x_shape = inputs[0]->GetDeviceShapeAdaptively();
  auto num_dims = x_shape.size();
  is_null_input_ = CHECK_INT64_SHAPE_NULL(x_shape, kernel_name_, "input_x");
  if (is_null_input_) {
    if (InitSizeLists()) {
      return true;
    } else {
      return false;
    }
  }
  constexpr size_t MinDimSize = 2;
  if (num_dims < MinDimSize) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of input_x cannot be less than 2, but got "
                  << num_dims;
    return false;
  }
  std::string attr_format_str = GetFormatFromEnumToStr(format_);
  string::size_type pos = attr_format_str.find("C");
  if (pos == std::string::npos || pos >= num_dims) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', 'C' character should be in 'format', but got " << attr_format_str;
    return false;
  }

  // Expand to 4 dims for cudnnSetTensorNdDescriptorEx.
  auto cudnn_dims = std::max(num_dims, 4UL);
  std::unique_ptr<int[]> x_dims = std::make_unique<int[]>(cudnn_dims);
  std::unique_ptr<int[]> b_dims = std::make_unique<int[]>(cudnn_dims);
  for (size_t i = 0; i < cudnn_dims; i++) {
    x_dims[i] = (i < num_dims) ? LongToInt(x_shape[i]) : 1;
    b_dims[i] = (i == pos) ? LongToInt(x_shape[i]) : 1;
  }

  auto input_device_format = inputs[0]->GetFormat();
  auto cudnn_cal_format = (input_device_format == Format::NHWC) ? CUDNN_TENSOR_NHWC : CUDNN_TENSOR_NCHW;
  CHECK_CUDNN_RET_FLAG(
    kernel_name_,
    cudnnSetTensorNdDescriptorEx(x_desc_, cudnn_cal_format, cudnn_data_type_, SizeToInt(cudnn_dims), x_dims.get()),
    "cudnnSetTensorNdDescriptor failed");
  CHECK_CUDNN_RET_FLAG(
    kernel_name_,
    cudnnSetTensorNdDescriptorEx(b_desc_, cudnn_cal_format, cudnn_data_type_, SizeToInt(cudnn_dims), b_dims.get()),
    "cudnnSetTensorNdDescriptor failed");
  CHECK_CUDNN_RET_FLAG(
    kernel_name_, cudnnSetOpTensorDescriptor(op_desc_, CUDNN_OP_TENSOR_ADD, CUDNN_DATA_FLOAT, CUDNN_NOT_PROPAGATE_NAN),
    "cudnnSetOpTensorDescriptor failed");

  InitSizeLists();
  return true;
}

std::vector<KernelAttr> BiasAddGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(kernel_attr_.begin(), kernel_attr_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, bias_add_func> &item) { return item.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, BiasAdd, BiasAddGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
