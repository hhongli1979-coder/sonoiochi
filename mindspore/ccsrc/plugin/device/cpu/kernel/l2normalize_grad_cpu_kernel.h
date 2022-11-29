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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_L2NORMALIZE_GRAD_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_L2NORMALIZE_GRAD_CPU_KERNEL_H_

#include <vector>
#include <memory>
#include <map>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class L2NormalizeGradCpuKernelMod : public NativeCpuKernelMod, public MatchKernelHelper<L2NormalizeGradCpuKernelMod> {
 public:
  L2NormalizeGradCpuKernelMod() = default;
  ~L2NormalizeGradCpuKernelMod() override = default;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override {
    return kernel_func_(this, inputs, workspace, outputs);
  }

  const std::vector<std::pair<KernelAttr, KernelRunFunc>> &GetFuncList() const override;

  std::vector<KernelAttr> GetOpSupport() override { return OpSupport(); }

 private:
   int CheckInputShape(const ShapeVector &output_shape);

   std::vector<size_t> OneDimIndexToHighDimIndex(size_t one_dim_index);

   void HighDimIndexToOneDimIndex(size_t *one_dim_index, const std::vector<size_t> &high_dim_index);

   template <typename T>
   std::vector<T> GetVector(const std::vector<size_t> &high_dim_index, const T *x);

   template <typename T>
   void GetSumOfProduct(const std::vector<T> &x_vector, const std::vector<T> &y_vector, T *ss) const;

   template <typename T, typename S>
   void GetComplexSumOfProduct(const std::vector<T> &x_vector, const std::vector<T> &y_vector, S *ss) const;

   template <typename T>
   void GetOutput(const std::vector<T> &input_x_vector, const std::vector<T> &y_vector,
                  const std::vector<T> &dout_vector, const std::vector<size_t> &high_dim_index, T *output) const;

   template <typename T, typename S>
   void GetComplexOutput(const std::vector<T> &input_x_vector, const std::vector<T> &y_vector,
                         const std::vector<T> &dout_vector, const std::vector<size_t> &high_dim_index, T *output) const;

   template <typename T>
   bool LaunchKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                     const std::vector<kernel::AddressPtr> &outputs);

   template <typename T, typename S>
   bool LaunchComplexKernel(const std::vector<kernel::AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                            const std::vector<kernel::AddressPtr> &outputs);
   std::vector<ShapeVector> input_shape_list_;
   std::vector<size_t> dim_elem_num_list_;
   int axis_origin_{0};
   int axis_{0};
   float epsilon_{0};
   std::string kernel_name_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_L2NORMALIZE_GRAD_CPU_KERNEL_H_
