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
#include "plugin/device/gpu/kernel/arrays/lower_bound_gpu_kernel.h"
#include <utility>
namespace {
size_t kDataSizeThreshold_ = 4 * 1024;
}

namespace mindspore {
namespace kernel {

// bool LowerBoundGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
//                                     const std::vector<AddressPtr> &outputs) {
//   std::vector<void *> input_ptrs = ConvertPtrs(inputs);
//   std::vector<void *> work_ptrs = ConvertPtrs(workspace);
//   std::vector<void *> output_ptrs = ConvertPtrs(outputs);
//   if (helper_ptr_->Process(input_ptrs, output_ptrs, work_ptrs) != 0) {
//     return false;
//   }
//   return true;
// }

bool LowerBoundGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs) {
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<int64_t>> output_shapes;
  std::vector<int64_t> sorted_x_shape_ = inputs[0]->GetShapeVector();
  std::vector<int64_t> values_shape_ = inputs[1]->GetShapeVector();
  std::vector<int64_t> output_shape_ = outputs[0]->GetShapeVector();
  size_t size_exp = 2;
  if (sorted_x_shape_.size() != values_shape_.size() || sorted_x_shape_.size() != size_exp ||
      sorted_x_shape_[0] != values_shape_[0]) {
    MS_LOG(EXCEPTION) << "The shape of input is invalid.";
  }
  sorted_x_num_ = sorted_x_shape_[0] * sorted_x_shape_[1];
  values_num_ = values_shape_[0] * values_shape_[1];
  output_num_ = output_shape_[0] * output_shape_[1];
  if (values_num_ != output_num_) {
    MS_LOG(EXCEPTION) << "Infer the shape of output error.";
  }
  
  kernel_name_ = base_operator->name();
  // kernel_ptr_ = std::make_shared<ops::LowerBound>(base_operator->GetPrim());
  // auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  // if (!is_match) {
  //   MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
  //   return false;
  // }
  // kernel_func_ = func_list_[index].second;
  // unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndex0).first);
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  // std::vector<size_t> input_shape_ = std::vector<size_t>(inputs.at(kIndex0)->GetDeviceShapeAdaptively().begin(),
  //                                                        inputs.at(kIndex0)->GetDeviceShapeAdaptively().end());
  // input_elements_ = std::accumulate(input_shape_.begin(), input_shape_.end(), 1, std::multiplies<size_t>());
  // is_null_input_ = (input_elements_ == 0);
  // if (is_null_input_) {
  //   InitSizeLists();
  //   return true;
  // }
  int64_t input_sorted_x_dims = sorted_x_shape_.size();
  if (input_sorted_x_dims != 2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of 'x' should be 2-D, but got "
                      << input_sorted_x_dims << "-D.";
  }
  int64_t input_values_dims = values_shape_.size();
  if (input_values_dims != 2) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dimension of 'x' should be 2-D, but got "
                      << input_values_dims << "-D.";
  }
  InitSizeLists();
  if (!is_input_dynamic_shape_.has_value()) {
    bool is_input_dynamic_shape = false;
    for (const auto &input : inputs) {
      auto input_shape = input->GetShapeVector();
      if (std::any_of(input_shape.begin(), input_shape.end(), [](int64_t dim) { return dim < 0; })) {
        is_input_dynamic_shape = true;
        break;
      }
    }
    is_input_dynamic_shape_ = is_input_dynamic_shape;
  }
  return true;
}

bool LowerBoundGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs,
                                    const std::map<uint32_t, tensor::TensorPtr> &) {
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<int64_t>> output_shapes;
  std::vector<int64_t> sorted_x_shape_ = inputs[0]->GetShapeVector();
  std::vector<int64_t> values_shape_ = inputs[1]->GetShapeVector();
  std::vector<int64_t> output_shape_ = outputs[0]->GetShapeVector();
  std::vector<int64_t> inp_shape = inputs[0]->GetShapeVector();
  std::vector<int64_t> out_shape = outputs[0]->GetShapeVector();
  input_shapes.emplace_back(inp_shape);
  input_shapes.emplace_back(values_shape_);
  output_shapes.emplace_back(out_shape);
  // input_shapes.emplace_back(sorted_x_shape_);
  // input_shapes.emplace_back(values_shape_);
  // output_shapes.emplace_back(output_shape_);
  if (is_input_dynamic_shape_.has_value() && is_input_dynamic_shape_.value()) {
    DestroyResource();
    ResetResource();
    return Init(base_operator, inputs, outputs);
  } else {
    kernel_ptr_ = base_operator;
    return true;
  }
}

// void LowerBoundGpuKernelMod::Init(const CNodePtr &kernel_node) {

//   auto kernel_attr = GetKernelAttrFromNode(kernel_node);
//   std::vector<KernelAttr> support_list;
//   (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
//                        [](const std::pair<KernelAttr, LowerBoundFunc> &pair) { return pair.first; });
//   auto [is_match, index] = MatchKernelAttr(kernel_attr, support_list);
//   if (!is_match) {
//     MS_LOG(EXCEPTION) << "LowerBound does not support this kernel data type: " << kernel_attr;
//   }
//   kernel_func_ = func_list_[index].second;
// }

template <typename I, typename O>
bool LowerBoundGpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs,
                                          const std::vector<AddressPtr> &workspace,
                                          const std::vector<AddressPtr> &outputs) {
  auto sorted_x_data_addr = GetDeviceAddress<I *>(inputs[0]->addr);
  auto values_data_addr = GetDeviceAddress<I *>(inputs[1]->addr);
  auto output_data_addr = GetDeviceAddress<O *>(outputs[0]->addr);
  // size_t sorted_x_data_column = sorted_x_shape_[1];
  // size_t values_data_column = values_shape_[1];
  size_t sorted_x_col_ = sorted_x_shape_[1];
  size_t values_col_ = values_shape_[1];
  // CalLowerBound(values_num_, &values_data_addr, &sorted_x_data_addr, &output_data_addr, &sorted_x_data_column,
  //              &values_data_column, reinterpret_cast<cudaStream_t>(cuda_stream_));
  CalLowerBound(size_t size, size_t sorted_x_col_, size_t values_col_, const T *sorted_x, const T *values, S *output,
                   const uint32_t &device_id, cudaStream_t cuda_stream) 
  return true;
  // auto task = [this, &values_data_addr, &sorted_x_data_addr, &output_data_addr, &sorted_x_data_column,
  //              &values_data_column](size_t start, size_t end) {
  //   const size_t kTwo = 2;
  //   for (size_t i = 0; i < this->values_num_; i++) {
  //     size_t seq_row = i / values_data_column;
  //     size_t low = seq_row * sorted_x_data_column;
  //     size_t up = (seq_row + 1) * sorted_x_data_column - 1;
  //     while (low <= up) {
  //       size_t mid = (low + up) / kTwo;
  //       if (values_data_addr[i] <= sorted_x_data_addr[mid]) {
  //         up = mid - 1;
  //       } else {
  //         low = mid + 1;
  //       }
  //     }
  //     output_data_addr[i] = static_cast<O>(low - seq_row * sorted_x_data_column);
  //   }
  // };
  // const size_t kDataSizeThreshold_ = 4 * 1024;
  // if (values_num_ * sizeof(I) < kDataSizeThreshold_) {
  //   task(0, values_num_);
  // } else {
  //   GPUKernelUtils::ParallelFor(task, values_num_);
  // }
  // return true;
}

std::vector<std::pair<KernelAttr, LowerBoundGpuKernelMod::LowerBoundFunc>> LowerBoundGpuKernelMod::func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<float16, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<float, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<double, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<int8_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<int16_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<int32_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<int64_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<uint8_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt32),
   &LowerBoundGpuKernelMod::LaunchKernel<uint16_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<float16, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<float, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<double, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<int8_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<int16_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<int32_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<int64_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeUInt8).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<uint8_t, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeUInt16).AddOutputAttr(kNumberTypeInt64),
   &LowerBoundGpuKernelMod::LaunchKernel<uint16_t, int64_t>}};

std::vector<KernelAttr> LowerBoundGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, LowerBoundFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, LowerBound, LowerBoundGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
