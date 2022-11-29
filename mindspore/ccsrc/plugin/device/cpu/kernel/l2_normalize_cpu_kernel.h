/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_L2_NORMALIZE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_L2_NORMALIZE_CPU_KERNEL_H_

#include <vector>
#include <memory>
#include <map>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class L2NormalizeCpuKernelMod : public NativeCpuKernelMod, public MatchKernelHelper<L2NormalizeCpuKernelMod>{
 public:
  L2NormalizeCpuKernelMod() = default;
  ~L2NormalizeCpuKernelMod() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;

  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
   template <typename T>
   void CalcDenominator(const T *input_addr, const size_t reduce_size, const int dims,
                        std::unique_ptr<T[]> *denominator_addr);

   template <typename T>
   void CalcOutput(const T *input_addr, const ShapeVector &reduce_shape, const size_t output_size, T *output_addr,
                   std::unique_ptr<T[]> const &denominator_addr);

   template <typename T, typename S>
   void CalcComplexDenominator(const T *input_addr, const size_t reduce_size, const int dims,
                               std::unique_ptr<S[]> *denominator_addr);

   template <typename T, typename S>
   void CalcComplexOutput(const T *input_addr, const ShapeVector &reduce_shape, const size_t output_size, T *output_addr,
                          std::unique_ptr<S[]> const &denominator_addr);

   TransposeIterator GetTranBaseIter(const int dims, int &tride);

   template <typename T>
   bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                     const std::vector<kernel::AddressPtr> &outputs);

   template <typename T, typename S>
   bool LaunchComplexKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                            const std::vector<kernel::AddressPtr> &outputs);

   ShapeVector input_shape_;
   ShapeVector output_shape_;
   float epsilon_{0};
   int axis_{0};
   std::string kernel_name_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_L2_NORMALIZE_CPU_KERNEL_H_
