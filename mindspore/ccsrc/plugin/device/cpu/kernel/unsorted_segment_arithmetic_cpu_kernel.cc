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

#include "plugin/device/cpu/kernel/unsorted_segment_arithmetic_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kUnsortedSegmentArithInputsNum = 2;
constexpr size_t kUnsortedSegmentArithOutputsNum = 1;
}  // namespace

template <typename T, typename S>
class UnsortedSegmentArithmeticCpuKernelFunc : public CpuKernelFunc {
 public:
  UnsortedSegmentArithmeticCpuKernelFunc() = default;
  ~UnsortedSegmentArithmeticCpuKernelFunc() override = default;

  bool RunFunc(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
               const std::vector<AddressPtr> &outputs) override;

  bool InitFunc(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                const std::vector<KernelTensorPtr> &outputs) override;

  int ResizeFunc(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
                 const std::vector<KernelTensorPtr> &outputs,
                 const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) override;

 private:
  using ArithComputeFunc = std::function<void(const T &in, T &out)>;
  ArithComputeFunc compute_func_;
  T init_value_;
  size_t comp_size_ = 1;
  size_t loop_size_ = 1;
  size_t out_size_ = 1;
};

template <typename T, typename S>
bool UnsortedSegmentArithmeticCpuKernelFunc<T, S>::InitFunc(const BaseOperatorPtr &base_operator,
                                                            const std::vector<KernelTensorPtr> &inputs,
                                                            const std::vector<KernelTensorPtr> &outputs) {
  auto kernel_name = base_operator->name();
  static const std::map<std::string, ArithComputeFunc> UnsortedSegmentArithmeticFuncMap{
    {prim::kPrimUnsortedSegmentProd->name(), [](const T &in, T &out) { out = in * out; }},
    {prim::kPrimUnsortedSegmentMax->name(), [](const T &in, T &out) { out = std::max(in, out); }},
    {prim::kPrimUnsortedSegmentMin->name(), [](const T &in, T &out) { out = std::min(in, out); }}};

  if (UnsortedSegmentArithmeticFuncMap.find(kernel_name) == UnsortedSegmentArithmeticFuncMap.end()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name << "', the current operator does not support this operation.";
    return false;
  }
  compute_func_ = UnsortedSegmentArithmeticFuncMap.at(kernel_name);

  static const std::map<std::string, T> UnsortedSegmentArithmeticInitValueMap{
    {prim::kPrimUnsortedSegmentProd->name(), 1},
    {prim::kPrimUnsortedSegmentMax->name(), -std::numeric_limits<T>::max()},
    {prim::kPrimUnsortedSegmentMin->name(), std::numeric_limits<T>::max()}};

  if (UnsortedSegmentArithmeticInitValueMap.find(kernel_name) == UnsortedSegmentArithmeticInitValueMap.end()) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name << "', the current operator does not support this operation.";
    return false;
  }
  init_value_ = UnsortedSegmentArithmeticInitValueMap.at(kernel_name);
  return true;
}

template <typename T, typename S>
int UnsortedSegmentArithmeticCpuKernelFunc<T, S>::ResizeFunc(
  const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
  const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  auto in_shape = inputs[kIndex0]->GetShapeVector();
  auto out_shape = outputs[kIndex0]->GetShapeVector();

  comp_size_ = 1;
  out_size_ = out_shape[0];
  for (size_t i = 1; i < out_shape.size(); i++) {
    comp_size_ *= out_shape[i];
    out_size_ *= out_shape[i];
  }
  loop_size_ = 1;
  for (size_t i = 0; i < in_shape.size(); i++) {
    loop_size_ *= in_shape[i];
  }
  loop_size_ /= comp_size_;
  return KRET_OK;
}

template <typename T, typename S>
bool UnsortedSegmentArithmeticCpuKernelFunc<T, S>::RunFunc(const std::vector<kernel::AddressPtr> &inputs,
                                                           const std::vector<kernel::AddressPtr> &,
                                                           const std::vector<kernel::AddressPtr> &outputs) {
  T *input_addr = reinterpret_cast<T *>(inputs[kIndex0]->addr);
  S *indices_addr = reinterpret_cast<S *>(inputs[kIndex1]->addr);
  T *output_addr = reinterpret_cast<T *>(outputs[kIndex0]->addr);
  for (size_t i = 0; i < out_size_; i++) {
    output_addr[i] = init_value_;
  }

  for (size_t loop = 0; loop < loop_size_; loop++) {
    auto output_index = indices_addr[loop];
    T *cur_input = input_addr + loop * comp_size_;
    T *cur_output = output_addr + output_index * comp_size_;
    for (size_t comp = 0; comp < comp_size_; comp++) {
      compute_func_(cur_input[comp], cur_output[comp]);
    }
  }
  return true;
}

template <typename T, typename S>
std::shared_ptr<CpuKernelFunc> SpecializeUnsortedSegArithFunc() {
  return std::make_shared<UnsortedSegmentArithmeticCpuKernelFunc<T, S>>();
}
using UnsortedSegArithFuncCreator = std::function<std::shared_ptr<CpuKernelFunc>()>;
static std::vector<std::pair<KernelAttr, UnsortedSegArithFuncCreator>> func_list_ = {
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeFloat32),
   SpecializeUnsortedSegArithFunc<float, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeFloat32),
   SpecializeUnsortedSegArithFunc<float, int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   SpecializeUnsortedSegArithFunc<int32_t, int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt32),
   SpecializeUnsortedSegArithFunc<int32_t, int64_t>}};

std::vector<KernelAttr> UnsortedSegmentArithmeticCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, UnsortedSegArithFuncCreator> &pair) { return pair.first; });

  return support_list;
}

int UnsortedSegmentArithmeticCpuKernelMod::Resize(const BaseOperatorPtr &base_operator,
                                                  const std::vector<KernelTensorPtr> &inputs,
                                                  const std::vector<KernelTensorPtr> &outputs,
                                                  const std::map<uint32_t, tensor::TensorPtr> &inputsOnHost) {
  int ret = KRET_OK;
  if ((ret = NativeCpuKernelMod::Resize(base_operator, inputs, outputs, inputsOnHost)) != KRET_OK) {
    return ret;
  }
  return func_obj_->ResizeFunc(base_operator, inputs, outputs, inputsOnHost);
}

bool UnsortedSegmentArithmeticCpuKernelMod::Init(const BaseOperatorPtr &base_operator,
                                                 const std::vector<KernelTensorPtr> &inputs,
                                                 const std::vector<KernelTensorPtr> &outputs) {
  kernel_name_ = base_operator->name();
  auto tensor_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(tensor_attr, GetOpSupport());
  if (!is_match) {
    return false;
  }

  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kUnsortedSegmentArithInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kUnsortedSegmentArithOutputsNum, kernel_name_);

  func_obj_ = func_list_[index].second();
  return func_obj_->InitFunc(base_operator, inputs, outputs);
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, UnsortedSegmentMin, UnsortedSegmentArithmeticCpuKernelMod);
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, UnsortedSegmentMax, UnsortedSegmentArithmeticCpuKernelMod);
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, UnsortedSegmentProd, UnsortedSegmentArithmeticCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
