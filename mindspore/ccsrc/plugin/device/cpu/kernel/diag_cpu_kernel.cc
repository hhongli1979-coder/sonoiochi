/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/diag_cpu_kernel.h"
#include <algorithm>
#include <utility>
#include <complex>

namespace mindspore {
namespace kernel {
namespace{
constexpr size_t kDiagInputsNum = 1;
constexpr size_t kDiagOutputsNum = 1;
constexpr int64_t kParallelDataNums = 80 * 32;
constexpr int64_t kParallelDataNumsMid = 8 * 1024;
constexpr bool kDiagComputeOk = true;
constexpr bool kDiagComputeFailed = false;

template<typename InputIt, typename T>
T GetNumElements(InputIt first, InputIt last, T init) {
  for (; first != last; ++first) {
    init = std::move(init) * (*first);
  }
  return init;
}
} // namespace

void DiagCpuKernelMod::InitKernel(const CNodePtr &kernel_node) { 
  MS_EXCEPTION_IF_NULL(kernel_node); 

  node_wpt_ = kernel_node;
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);

	auto kernel_attr = GetKernelAttrFromNode(kernel_node);
    auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
    if (!is_match) {
        MS_LOG(EXCEPTION) << "Diag does not support this kernel data type: " << kernel_attr;
    }
    kernel_func_ = func_list_[index].second;
}


template <typename T>
bool DiagCpuKernelMod::LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                                    const std::vector<AddressPtr> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kDiagInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kDiagOutputsNum, kernel_name_);

  auto x_shape_vector = AnfAlgo::GetInputDeviceShape(node_wpt_, 0);

  auto aptr = reinterpret_cast<T *>(inputs[0]->addr);
  auto xptr = reinterpret_cast<T *>(outputs[0]->addr);
  
  int64_t data_num = 1;
  data_num = GetNumElements(x_shape_vector.begin(), x_shape_vector.end(), data_num);
  int64_t data_size = data_num * sizeof(T);

  if (data_size <= kParallelDataNums) {
    std::fill(xptr, xptr + data_num * data_num, T());
    for (int64_t index = 0; index < data_num; index++) {
      *(xptr + (1 + data_num) * index) = *(aptr + index);
    }
  } else {
    uint32_t min_core_num = 1;
    uint32_t max_core_num = 1;
        // std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
    if (data_size <= kParallelDataNumsMid) {
      max_core_num = std::min(max_core_num, 4U);  // up to 4 cpu cores
    }
    if (max_core_num > data_num) {
      max_core_num = data_num;
    }

    auto sharder_diag = [&](int64_t start, int64_t end) {
      std::fill(xptr + data_num * start, xptr + data_num * end, T());
      for (int64_t index = start; index < end; index++) {
        *(xptr + (1 + data_num) * index) = *(aptr + index);
      }
    };
    ParallelLaunchAutoSearch(sharder_diag, data_num / max_core_num, this, &parallel_search_info_);
  } 

  return kDiagComputeOk;
}


std::vector<std::pair<KernelAttr, DiagCpuKernelMod::DiagFunc>> func_list = {
  {KernelAttr().AddInputAttr(kNumberTypeInt32).AddOutputAttr(kNumberTypeInt32),
   &DiagCpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr().AddInputAttr(kNumberTypeInt64).AddOutputAttr(kNumberTypeInt64),
   &DiagCpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat16).AddOutputAttr(kNumberTypeFloat16),
   &DiagCpuKernelMod::LaunchKernel<float16>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat32).AddOutputAttr(kNumberTypeFloat32),
   &DiagCpuKernelMod::LaunchKernel<float>},
  {KernelAttr().AddInputAttr(kNumberTypeFloat64).AddOutputAttr(kNumberTypeFloat64),
   &DiagCpuKernelMod::LaunchKernel<double>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex64).AddOutputAttr(kNumberTypeComplex64),
   &DiagCpuKernelMod::LaunchKernel<std::complex<float>>},
  {KernelAttr().AddInputAttr(kNumberTypeComplex128).AddOutputAttr(kNumberTypeComplex128),
   &DiagCpuKernelMod::LaunchKernel<std::complex<double>>}};


std::vector<KernelAttr> DiagCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, DiagFunc> &pair) { return pair.first; });
  return support_list;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Diag, DiagCpuKernelMod);

} // namespace kernel
} // namespace mindspore