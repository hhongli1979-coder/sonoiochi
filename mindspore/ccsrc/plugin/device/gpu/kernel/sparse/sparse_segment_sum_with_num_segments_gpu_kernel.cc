/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/gpu/kernel/sparse/sparse_segment_sum_with_num_segments_gpu_kernel.h"

namespace mindspore {
namespace kernel {
bool SparseSegmentSumWithNumSegmentsGpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                         const std::vector<KernelTensorPtr> &inputs,
                                                         const std::vector<KernelTensorPtr> &outputs) {
  std::cout << "SparseSegmentSumWithNumSegmentsGpuKernelMod::Init" << std::endl;
  constexpr size_t inputs_num = 4;
  constexpr size_t outputs_num = 1;
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), inputs_num, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), outputs_num, kernel_name_);
  kernel_name_ = base_operator->GetPrim()->name();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << kernel_name_ << " does not support this kernel data type: " << kernel_attr << ".";
    return false;
  }
  kernel_func_ = func_list_[index].second;
  unit_x_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  unit_indices_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex1).first);
  unit_segment_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex2).first);
  std::cout << "SparseSegmentSumWithNumSegmentsGpuKernelMod::InitOver" << std::endl;
  return true;
}

int SparseSegmentSumWithNumSegmentsGpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                          const std::vector<KernelTensorPtr> &inputs,
                                                          const std::vector<KernelTensorPtr> &outputs,
                                                          const std::map<uint32_t, tensor::TensorPtr> &) {
  std::cout << "SparseSegmentSumWithNumSegmentsGpuKernelMod::Resize" << std::endl;
  for (const auto &input : inputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto input_shape = input->GetShapeVector();
    if (!IsValidShape(input_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  for (const auto &output : outputs) {
    // If any input shape contains -1, means input shape is dynamic, so just return do nothing.
    auto output_shape = output->GetShapeVector();
    if (!IsValidShape(output_shape)) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  ResetResource();
  std::vector<int64_t> output_shape = outputs.at(kIndex0)->GetShapeVector();
  std::cout << "output_shape[0]" << std::endl;
  std::cout << output_shape[0] << std::endl;
  std::cout << "output_shape[1]" << std::endl;
  std::cout << output_shape[1] << std::endl;
  output_elements_ = std::accumulate(output_shape.begin(), output_shape.end(), 1, std::multiplies<int64_t>());
  if (output_elements_ == 0) {
    is_null_input_ = true;
  }
  std::vector<int64_t> x_shape = inputs.at(kIndex0)->GetShapeVector();
  std::cout << "x_shape[0]" << std::endl;
  std::cout << x_shape[0] << std::endl;
  std::cout << "x_shape[1]" << std::endl;
  std::cout << x_shape[1] << std::endl;

  int64_t x_elements = std::accumulate(x_shape.begin(), x_shape.end(), int64_t(1), std::multiplies{});
  std::cout << "x_elements" << std::endl;
  std::cout << x_elements << std::endl;

  outer_size_ = x_shape.front();
  std::cout << "outer_size_" << std::endl;
  std::cout << outer_size_ << std::endl;

  inner_size_ = x_elements / x_shape.front();
  std::cout << "inner_size_" << std::endl;
  std::cout << inner_size_ << std::endl;

  std::vector<int64_t> indices_shape = inputs.at(kIndex1)->GetShapeVector();
  std::cout << "indices_shape[0]" << std::endl;
  std::cout << indices_shape[0] << std::endl;

  indices_elements_ = std::accumulate(indices_shape.begin(), indices_shape.end(), int64_t(1), std::multiplies{});
  std::cout << "indices_elements_" << std::endl;
  std::cout << indices_elements_ << std::endl;

  segment_elements_ = LongToSize(output_shape.front());
  std::cout << "segment_elements_" << std::endl;
  std::cout << segment_elements_ << std::endl;

  size_t input_x_size = x_elements * unit_x_size_;
  size_t input_indices_size = indices_elements_ * unit_indices_size_;
  size_t input_segment_size = segment_elements_ * unit_segment_size_;
  size_t output_size = output_elements_ * unit_x_size_;
  input_size_list_.push_back(input_x_size);
  input_size_list_.push_back(input_indices_size);
  input_size_list_.push_back(input_segment_size);
  output_size_list_.push_back(output_size);
  workspace_size_list_.push_back((segment_elements_ + 1) * sizeof(size_t));
  std::cout << "workspace_size_list_.push_back" << std::endl;
  std::cout << "SparseSegmentSumWithNumSegmentsGpuKernelMod::ResizeOver" << std::endl;
  return KRET_OK;
}

template <typename T, typename S>
bool SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                                                 const std::vector<AddressPtr> &workspace,
                                                                 const std::vector<AddressPtr> &outputs) {
  auto x_ptr = GetDeviceAddress<T>(inputs, kIndex0);
  auto indices_ptr = GetDeviceAddress<S>(inputs, kIndex1);
  auto segment_ids_ptr = GetDeviceAddress<S>(inputs, kIndex2);
  auto segment_pos_ptr = GetDeviceAddress<size_t>(workspace, kIndex0);
  auto y_ptr = GetDeviceAddress<T>(outputs, kIndex0);

  bool is_nullptr = (x_ptr == nullptr) || (indices_ptr == nullptr) || (segment_ids_ptr == nullptr) ||
                    (segment_pos_ptr == nullptr) || (y_ptr == nullptr);
  if (is_nullptr) {
    return false;
  }

  SparseSegmentSumWithNumSegments(x_ptr, indices_ptr, segment_ids_ptr, segment_pos_ptr, outer_size_, inner_size_,
                                    indices_elements_, segment_elements_, y_ptr, device_id_,
                                    reinterpret_cast<cudaStream_t>(cuda_stream_));
  return true;
}

std::vector<std::pair<KernelAttr, SparseSegmentSumWithNumSegmentsGpuKernelMod::SSSNWNSLaunchFunc>>
  SparseSegmentSumWithNumSegmentsGpuKernelMod::func_list_ = {{
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat16),
     &SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel<half, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat32),
     &SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel<float, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddInputAttr(kNumberTypeInt32)
       .AddOutputAttr(kNumberTypeFloat64),
     &SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel<double, int32_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat16),
     &SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel<half, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat32),
     &SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel<float, int64_t>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddInputAttr(kNumberTypeInt64)
       .AddOutputAttr(kNumberTypeFloat64),
     &SparseSegmentSumWithNumSegmentsGpuKernelMod::LaunchKernel<double, int64_t>},
  }};

std::vector<KernelAttr> SparseSegmentSumWithNumSegmentsGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, SparseSegmentSumWithNumSegmentsGpuKernelMod::SSSWNSLaunchFunc> &pair) {
      return pair.first;
    });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, SparseSegmentSumWithNumSegments, SparseSegmentSumWithNumSegmentsGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
