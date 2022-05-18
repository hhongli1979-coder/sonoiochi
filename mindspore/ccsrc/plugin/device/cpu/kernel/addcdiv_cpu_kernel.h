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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADDCDIV_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADDCDIV_CPU_KERNEL_H_

#include <iostream>
#include <string>
#include <vector>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"
#include "plugin/device/cpu/kernel/nnacl/arithmetic.h"

namespace mindspore {
namespace kernel {
class AddcdivCpuKernelMod : public NativeCpuKernelMod {
 public:
  AddcdivCpuKernelMod() = default;
  ~AddcdivCpuKernelMod() override = default;

  void InitKernel(const CNodePtr &kernel_node);

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 protected:
  std::vector<KernelAttr> GetOpSupport() override;

 private:
  TypeId dtype_{kTypeUnknown};
  std::vector<size_t> input_shape0_;
  std::vector<size_t> input_shape1_;
  std::vector<size_t> input_shape2_;
  std::vector<size_t> input_shape3_;
  std::vector<size_t> output_shape_;
  size_t data_shape_size_{0};
  size_t inputx_shape_size_{0};
  size_t inputy_shape_size_{0};
  size_t value_shape_size_{0};
  size_t output_size_{0};
  ArithmeticParameter mul_para_{};

  template <typename T>
  void AddcdivAdd(const T *input1, const T *input2, T *output);
  template <typename T>
  void AddcdivMul(const T *input1, const T *input2, T *output);
  template <typename T>
  void AddcdivDiv(const T *input1, const T *input2, T *output);
  template <typename T>
  bool AddcdivCompute(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);

  template <typename T>
  void AddcdivAdd_Div(const T *input1, const T *input2, const T *input3, T *output);

//  template <typename T>
//  void AddcdivAddSp(const T *input1, const T *input2, T *output);
//  template <typename T>
//  void AddcdivMulSp(const double *input1, const double *input2, T *output);
//  template <typename T>
//  void AddcdivDivSp(const double *input1, const double *input2, double *output);
//  template <typename T>
//  bool AddcdivComputeSp(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_ADDCDIV_CPU_KERNEL_H_
