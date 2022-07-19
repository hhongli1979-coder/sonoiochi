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
//#include "ops/edit_distance.h"
#include "plugin/device/cpu/kernel/edit_distance_cpu_kernel.h"
#include <memory.h>
#include <ctime>
#include <string>
#include <functional>
#include <algorithm>
#include <map>

namespace mindspore {
namespace kernel {
namespace {
constexpr char normalize[] = "normalize";
constexpr size_t kMaximumInputsNum = 6;
constexpr size_t kMaximumOutputsNum = 1;
}  // namespace
bool EditDistanceCpuKernelMod::Init(const BaseOperatorPtr &base_operator, 
                                    const std::vector<KernelTensorPtr> &inputs,
                                    const std::vector<KernelTensorPtr> &outputs) {
  MS_EXCEPTION_IF_NULL(base_operator);
  kernel_name_ = base_operator->name();

  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);

  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(EXCEPTION) << "EditDistance does not support this kernel data type: " << kernel_attr;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int EditDistanceCpuKernelMod::Resize(const BaseOperatorPtr &base_operator, 
                                  const std::vector<KernelTensorPtr> &inputs,
                                  const std::vector<KernelTensorPtr> &outputs,
								  const std::map<uint32_t, tensor::TensorPtr> &){
	if (int ret = KernelMod::Resize(base_operator, inputs, outputs); ret != KRET_OK) {
    	return ret;
    }
	for (size_t i = 0; i < kMaximumInputsNum; ++i) {
	    shapes_.push_back(inputs[i]->GetShapeVector());
	}
	shapes_.push_back(outputs[0]->GetShapeVector());
	return KRET_OK;
}

template <typename T1, typename T2>
bool EditDistanceCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                            const std::vector<AddressPtr> &,
                                            const std::vector<kernel::AddressPtr> &outputs) {
  MS_LOG(INFO) << "EditDistance kernel launch begin.";
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kMaximumInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kMaximumOutputsNum, kernel_name_);

  // const auto *hypothesis_indices_addr = reinterpret_cast<T1 *>(inputs[0]->addr);
  // const auto *hypothesis_values_addr = reinterpret_cast<T2 *>(inputs[1]->addr);
  // const auto *hypothesis_shape_addr = reinterpret_cast<T1 *>(inputs[2]->addr);
  // const auto *truth_indices_addr = reinterpret_cast<T1 *>(inputs[3]->addr);
  // const auto *truth_values_addr = reinterpret_cast<T2 *>(inputs[4]->addr);
  // const auto *truth_shape_addr = reinterpret_cast<T1 *>(inputs[5]->addr);

  auto *output_addr = reinterpret_cast<T2 *>(outputs[0]->addr);
  
  std::vector<int64_t> &output_shape = shapes_[kIndex6];
  std::vector<int64_t> output_strides(output_shape.size());
  output_strides[output_shape.size() - 1] = 1;
  for (int d = output_shape.size() - 2; d >= 0; --d) {
    output_strides[d] = output_strides[d + 1] * output_shape[d + 1];
  }

  std::vector<int64_t> test_pla(output_shape.size());
  for (int d = output_shape.size() - 1; d >= 0; --d) {
    test_pla[d]=1;
  }
  auto loc = std::inner_product(test_pla.begin(), test_pla.end(), output_strides.begin(), int64_t {0});
  *(output_addr)=static_cast<T2>(1);
  *(output_addr+loc)=static_cast<T2>(2);

  // *(output_addr)=reinterpret_cast<T2>(output_shape.size());

  std::vector<T2> truth_seq;
  truth_seq.push_back(static_cast<T2>(2));
  truth_seq.push_back(static_cast<T2>(3));
  std::vector<T2> hypothesis_seq;
  hypothesis_seq.push_back(static_cast<T2>(1));
  auto cmp = std::equal_to<T2>();
  *(output_addr+loc) = LevenshteinDistance<T2>(
    truth_seq,
    hypothesis_seq, 
    cmp);

  return true;
}

std::vector<std::pair<KernelAttr, EditDistanceCpuKernelMod::EditDistanceFunc>>
    EditDistanceCpuKernelMod::func_list_ = {{KernelAttr()
                                                .AddInputAttr(kNumberTypeInt64)
                                                .AddInputAttr(kNumberTypeFloat32)
                                                .AddInputAttr(kNumberTypeInt64)
                                                .AddInputAttr(kNumberTypeInt64)
                                                .AddInputAttr(kNumberTypeFloat32)
                                                .AddInputAttr(kNumberTypeInt64)
                                                .AddOutputAttr(kNumberTypeFloat32),
                                            &EditDistanceCpuKernelMod::LaunchKernel<int64_t, float>}};

std::vector<KernelAttr> EditDistanceCpuKernelMod::GetOpSupport() {
    std::vector<KernelAttr> support_list;
    (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                        [](const std::pair<KernelAttr, EditDistanceFunc> &pair) { return pair.first; });
    return support_list;
}

 MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, EditDistance, EditDistanceCpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
