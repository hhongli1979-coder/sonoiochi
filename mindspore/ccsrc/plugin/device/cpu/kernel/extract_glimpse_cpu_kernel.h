/**
 * Copyright 2021-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EXTRACT_GLIMPSE_CPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_EXTRACT_GLIMPSE_CPU_KERNEL_H_

#include <vector>
#include <utility>
#include <memory>

#include <unordered_map>
#include <algorithm>

#include "plugin/device/cpu/kernel/cpu_kernel.h"
#include "plugin/factory/ms_factory.h"

namespace mindspore {
namespace kernel {
class ExtractGlimpseCPUKernel : public NativeCpuKernelMod {
 public:
  ExtractGlimpseCPUKernel() = default;
  ~ExtractGlimpseCPUKernel() override = default;

  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  TypeId input_shape_type{kNumberTypeFloat32};
  TypeId size_shape_type{kNumberTypeInt32};
  TypeId offsets_shape_type{kNumberTypeFloat32};
  TypeId output_shape_type{kNumberTypeFloat32};
  std::vector<size_t> input_shape;
  std::vector<size_t> size_shape;
  std::vector<size_t> offsets_shape;
  std::vector<size_t> output_shape;
  bool centered;
  bool normalized;
  bool uniform_noise;
  string noise;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_CPU_FUSED_CAST_ADAM_WEIGHT_DECAY_CPU_KERNEL_H_
