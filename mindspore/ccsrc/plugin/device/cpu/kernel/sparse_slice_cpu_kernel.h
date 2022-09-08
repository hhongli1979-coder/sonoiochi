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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_SPARSE_SLICE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_SPARSE_SLICE_CPU_KERNEL_H_

#pragma once

#include <vector>
#include <memory>
#include <string>
#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class SparseSliceCpuKernelMod : public DeprecatedNativeCpuKernelMod {
 public:
  SparseSliceCpuKernelMod() = default;
  ~SparseSliceCpuKernelMod() override = default;
  
  void InitKernel(const CNodePtr &kernel_node) override;
  
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  template <typename T>
  void LaunchKernel(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs);
  void CheckParam(const CNodePtr &kernel_node);
  template <typename T, typename S>
  void CheckSparseIndicesLegal(void *indices_addr, void *shape_addr, size_t num, std::string x_name);
  
  template <typename T>
  void Slice(int64_t *input_indices, T *input_values, int64_t *input_shape, int64_t *start, int64_t *size, 
             int64_t *output_indices, T *output_values, int64_t *output_shape);
  
  TypeId output_values_dtype_{kTypeUnknown};
  TypeId input_indices_dtype_{kTypeUnknown};
  TypeId input_shape_dtype_{kTypeUnknown};
  TypeId input_start_dtype_{kTypeUnknown};
  TypeId input_size_dtype_{kTypeUnknown};
  std::vector<int64_t> input_indices_shape_;
  std::vector<int64_t> input_values_shape_;
  std::vector<int64_t> input_size_shape_;
  std::vector<int64_t> output_indices_shape_;
  std::vector<int64_t> output_values_shape_;
  std::vector<int64_t> output_shape_;
  size_t input_indices_num_{0};
  size_t input_values_num_{0};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_CPU_KERNEL_SPARSE_SLICE_CPU_KERNEL_H_