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

#include "plugin/device/gpu/kernel/arrays/nth_element_gpu_kernel.h"
#include <utility>
namespace mindspore {
namespace kernel {
namespace {
template <typename T>
std::unique_ptr<cukernel::GpuKernelHelperBase> CreateNthElementKernelPtr(const std::string &kernel_name,
                                                                         const uint32_t &device_id) {
  return std::make_unique<cukernel::NthElementHelperGpuKernel<T>>(kernel_name, device_id);
}
using NthElementPtrCreatorFunc =
  std::function<std::unique_ptr<cukernel::GpuKernelHelperBase>(const std::string &, const uint32_t &)>;

const std::vector<std::pair<KernelAttr, NthElementPtrCreatorFunc>> kernel_attr = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
   CreateNthElementKernelPtr<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat16),
   CreateNthElementKernelPtr<half>},
  {KernelAttr().AddInputAttr(kNumberTypeInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt8),
   CreateNthElementKernelPtr<int8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt16),
   CreateNthElementKernelPtr<uint16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt16).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt16),
   CreateNthElementKernelPtr<int16_t>},
  {KernelAttr().AddInputAttr(kNumberTypeUInt8).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeUInt8),
   CreateNthElementKernelPtr<uint8_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   CreateNthElementKernelPtr<int32_t>}
  //  ,
  // {KernelAttr().AddInputAttr(kNumberTypeInt64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt64),
  //  CreateNthElementKernelPtr<int64_t>},
  // {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat64),
  //  CreateNthElementKernelPtr<double>},
};
}  // namespace

bool NthElementGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                    const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  std::cout << "==========cc in Launch==================" << std::endl;
  // int *n_ptr = GetDeviceAddress<int32_t>(inputs, 1);
  // n_ = *n_ptr;
  // std::cout << "=======================kernel.cc this->n= " << this->n_ << std::endl;
  // attr_ptr_->n = n_;
  // std::vector<void *> input_ptrs = ConvertPtrs(inputs);
  // void* input_0 = reinterpret_cast<void *>(inputs.at(kIndex0)->addr);
  // void* input_1 = reinterpret_cast<void *>(inputs.at(kIndex1)->addr);
  // std::vector<void *> input_ptrs;
  // input_ptrs.emplace_back(input_0);
  // input_ptrs.emplace_back(input_1);
  void *input_ptr = reinterpret_cast<void *>(inputs.at(kIndex0)->addr);
  void *input_n_ptr = reinterpret_cast<void *>(inputs.at(kIndex1)->addr);
 // int32_t *nn = reinterpret_cast<int32_t *>(input_n_ptr);
  std::vector<void *> input_ptrs = ConvertPtrs(inputs);
  std::cout << "========== input_ptrs ==================" << input_ptrs[0] << std::endl;
  std::cout << "========== addr ==================" << inputs.at(kIndex0)->addr << std::endl;
  std::cout << "========== input_ptr ==================" << input_ptr << std::endl;
  std::cout << "========== input_n_ptr ==================" << input_n_ptr << std::endl;
 // std::cout << "========== *input_n_ptr ==================" << *nn << std::endl;

  std::vector<void *> input_ptrs2;
  input_ptrs2.emplace_back(input_ptr);
  input_ptrs2.emplace_back(input_n_ptr);
  std::vector<void *> work_ptrs = ConvertPtrs(workspace);
  std::vector<void *> output_ptrs = ConvertPtrs(outputs);
  if (helper_ptr_->Process(input_ptrs, output_ptrs, work_ptrs, stream_ptr) != 0) {
    return false;
  }
  return true;
}

bool NthElementGpuKernelMod::Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs) {
  // auto kernel_ptr = std::dynamic_pointer_cast<ops::NthElement>(base_operator);
  auto kernel_ptr = std::make_shared<ops::NthElement>(base_operator->GetPrim());
  kernel_name_ = kernel_ptr->name();
  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' does not support this kernel type: " << kernel_attr;
    return false;
  }

  // attr_ptr_->reverse = kernel_ptr->get_reverse();
  helper_ptr_ = std::move(kernel_attr[index].second(kernel_name_, device_id_));
  helper_ptr_->SetKernelParam(attr_ptr_);

  // int32_t n_=tensor_attr.GetInputAttr(1);
  // std::vector<AddressPtr> input_n(1);
  // input_n.push_back(inputs.at(kIndex1)->GetData());
  // int32_t *n = reinterpret_cast<T *>(input_n.at(kIndex0)->addr);
  // n_ = *n;
  // attr_ptr_->n_ = n;
  //Resize(base_operator, inputs, outputs);
  std::cout << "========== in Init/resize over==================" << std::endl;
  return true;
}

int NthElementGpuKernelMod::Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                                   const std::vector<KernelTensorPtr> &outputs,
                                   const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<std::vector<int64_t>> output_shapes;
  // std::vector<std::vector<int64_t>> work_shapes;
  std::vector<int64_t> input_shape = inputs.at(kIndex0)->GetShapeVector();
  std::vector<int64_t> input_n_shape = inputs.at(kIndex1)->GetShapeVector();
  std::vector<int64_t> output_shape = outputs.at(kIndex0)->GetShapeVector();
  // std::cout << "==============print input_n_shape =============" << std::endl;
  // for(std::vector<int>::size_type i = 0; i != input_n_shape.size(); i++)
  // {  std::cout << input_n_shape[i] << std::endl; }

  // std::vector<int64_t>::size_type dims = output_shape.size();

  // std::vector<int64_t> output_sort_shape = std::vector<int64_t>(output_shape);
  // output_sort_shape.emplace_back((int64_t)n_);
  // std::vector<int64_t> output_sort_indices_shape = std::vector<int64_t>(output_sort_shape);
  input_shapes.emplace_back(input_shape);
  input_shapes.emplace_back(input_n_shape);
  output_shapes.emplace_back(output_shape);
  if (helper_ptr_->CalMemSize(input_shapes, output_shapes) == -1) {
    return KRET_RESIZE_FAILED;
  }
  input_size_list_ = helper_ptr_->GetInputSizeList();
  output_size_list_ = helper_ptr_->GetOutputSizeList();
  workspace_size_list_ = helper_ptr_->GetWorkSizeList();
  return KRET_OK;
}

// void NthElementGpuKernelMod::ResetResource() noexcept {
//   is_null_input_ = false;
//   reverse_ = false;
//   input_elements_ = 0;
//   input_n_val_ = 0;
//   input_size_list_.clear();
//   output_size_list_.clear();
//   workspace_size_list_.clear();
// }

std::vector<KernelAttr> NthElementGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(kernel_attr.begin(), kernel_attr.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, NthElementPtrCreatorFunc> &item) { return item.first; });
  return support_list;
}
// std::vector<std::pair<KernelAttr, NthElementGpuKernelMod::DropoutNdFunc>> NthElementGpuKernelMod::func_list_ = {
//   {KernelAttr().AddInputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeInt8).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<int8_t>},
//   {KernelAttr().AddInputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeInt16).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<int16_t>},
//   {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<int>},
//   {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<int64_t>},
//   {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<half>},
//   {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<float>},
//   {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeBool),
//    &DropoutNDGpuKernelMod::LaunchKernel<double>}};

// std::vector<KernelAttr> NthElementGpuKernelMod::GetOpSupport() {
//   std::vector<KernelAttr> support_list;
//   (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
//                        [](const std::pair<KernelAttr, NthElementFunc> &pair) { return pair.first; });
//   return support_list;
// }

MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, NthElement, NthElementGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
