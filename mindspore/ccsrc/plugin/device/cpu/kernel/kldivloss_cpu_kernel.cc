/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/cpu/kernel/kldivloss_cpu_kernel.h"
#include <Eigen/Core>
#include <algorithm>
#include <functional>
#include <utility>
#include <string>
namespace mindspore{
namespace kernel{
namespace {
constexpr std::size_t kKLDivLossInputNum{2};
constexpr std::size_t kKLDivLossOutputNum{1};
} // namespace

void KLDivLossCpuKernelMod::InitKernel(const CNodePtr &kernel_node){
    MS_EXCEPTION_IF_NULL(kernel_node);
    kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
    x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    target_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    y_shape = common::AnfAlgo::GetOutputInferShape(kernel_node, 0);
    reduction = common::AnfAlgo::GetNodeAttr<std::string>(kernel_node, "reduction");
    if(x_shape != target_shape){
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', the input x shape " << Vector2Str(x_shape) << "] must be equal to "
                        << "the input target shape " << Vector2Str(target_shape);
    }
    auto kernel_attr = GetKernelAttrFromNode(kernel_node);
    auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
    if (!is_match) {
      MS_LOG(EXCEPTION) << "KLDivLoss does not support this kernel data type: " << kernel_attr;
    }
    kernel_func_ = func_list_[index].second;
}

template <typename T>
bool KLDivLossCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                        const std::vector<kernel::AddressPtr> &outputs){
    CHECK_KERNEL_INPUTS_NUM(inputs.size(), kKLDivLossInputNum, kernel_name_);
    CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kKLDivLossOutputNum, kernel_name_);
    // x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 0);
    // target_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(kernel_node, 1);
    auto *x = reinterpret_cast<T *>(inputs[0]->addr);
    auto *target = reinterpret_cast<T *>(inputs[1]->addr);
    auto *out = reinterpret_cast<T *>(outputs[0]->addr);
    const size_t x_length = inputs[0]->size / sizeof(T);
    const size_t target_length = inputs[1]->size / sizeof(T);
    const size_t y_length = outputs[0]->size / sizeof(T);
    
    Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> >array_x(x, x_length, 1);
    Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> >array_target(target, target_length, 1);
    Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> >array_y(out, y_length, 1);
    if(reduction == "none"){
        array_y = array_target * (Eigen::log(array_target) - array_x);
        T constant_zero{0};
        for(size_t idx = 0; idx < y_length; ++idx){
            if(!(array_target(idx) > constant_zero)){
                array_y(idx) = constant_zero;
            }
        }
    }else{
        T *tmp_array = new T[x_length];
        Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1> >array_reduce(tmp_array, x_length, 1);
        array_reduce = array_target * (Eigen::log(array_target) - array_x);
        T constant_zero{0};
        for(size_t idx = 0; idx < y_length; ++idx){
            if(!(array_target(idx) > constant_zero)){
                array_reduce(idx) = constant_zero;
            }
        }
        if(reduction == "sum"){
          array_y(0) = array_reduce.sum();
        }else if(reduction == "batchmean"){
          array_y(0) = array_reduce.sum() / T(x_shape[0]);
        }else if(reduction == "mean"){
          array_y(0) = array_reduce.mean();
        }
    }
    return true;
    }
std::vector<std::pair<KernelAttr, KLDivLossCpuKernelMod::KLDivLossFunc>>
  KLDivLossCpuKernelMod::func_list_ = {
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat16)
       .AddInputAttr(kNumberTypeFloat16)
       .AddOutputAttr(kNumberTypeFloat16),
     &KLDivLossCpuKernelMod::LaunchKernel<Eigen::half>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat32)
       .AddInputAttr(kNumberTypeFloat32)
       .AddOutputAttr(kNumberTypeFloat32),
     &KLDivLossCpuKernelMod::LaunchKernel<float>},
    {KernelAttr()
       .AddInputAttr(kNumberTypeFloat64)
       .AddInputAttr(kNumberTypeFloat64)
       .AddOutputAttr(kNumberTypeFloat64),
     &KLDivLossCpuKernelMod::LaunchKernel<double>}};
std::vector<KernelAttr> KLDivLossCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, KLDivLossFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, KLDivLoss, KLDivLossCpuKernelMod);
} // kernel
} // mindspore