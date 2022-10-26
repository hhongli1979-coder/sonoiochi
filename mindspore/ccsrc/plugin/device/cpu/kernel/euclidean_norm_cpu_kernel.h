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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EUCLIDEANNORM_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EUCLIDEANNORM_CPU_KERNEL_H_

#include<memory>
#include<vector>
#include <utility>
#include "kernel/common_utils.h"
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore{
namespace kernel {
class EuclideanNormCpuKernelMod : public DeprecatedNativeCpuKernelMod {
  public:
   EuclideanNormCpuKernelMod() = default;
   ~EuclideanNormCpuKernelMod() override = default;

   void InitKernel(const CNodePtr &kernel_node) override;

   bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
               const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }
  
  std::vector<KernelAttr> GetOpSupport() override;

  private:
   template <typename t>
   void EuclideanNormTypical(t* input_data, int axes, double* output_data, std::vector<int64_t> dims, int32_t rank);

  //  template <typename type_x, typename, t>
  //  void EuclideanNormComplex(type_x* input_data, int axes, type_x* output_data, std::vector<int64_t> dims,
  //                            int32_t rank);

   void EuclideanNormProcess(double* input_data, int axes, double* output_data, std::vector<int64_t> dims,
                             int32_t rank);

   template <typename T>
   bool LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
                     const std::vector<AddressPtr> &outputs);

  //  template <typename T, typename t>
  //  bool LaunchKernelComplex(const std::vector<AddressPtr> &inputs, const std::vector<kernel::AddressPtr> &,
  //                    const std::vector<AddressPtr> &outputs);

   using EuclideanNormFunc =
     std::function<bool(EuclideanNormCpuKernelMod *, const std::vector<kernel::AddressPtr> &,
                       const std::vector<kernel::AddressPtr> &, const std::vector<kernel::AddressPtr> &)>;
   static std::vector<std::pair<KernelAttr, EuclideanNormFunc>> func_list_;
   EuclideanNormFunc kernel_func_;

   ShapeVector shape_;
   ShapeVector axes_shape;
   TypeId dtype_{kTypeUnknown};
};
}  //namespace kernel
}  //namespace mindspore
#endif  //MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EUCLIDEANNORM_CPU_KERNEL_H_
