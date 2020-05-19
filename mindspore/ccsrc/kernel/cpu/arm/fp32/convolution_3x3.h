/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_CONVOLUTION_3X3_H_
#define MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_CONVOLUTION_3X3_H_

#include <vector>
#include "kernel/cpu/cpu_kernel.h"
#include "mindspore/ccsrc/kernel/cpu/arm/common/convolution_base.h"

namespace mindspore {
namespace kernel {
class Convolution3x3CPUKernel : public ARMCPUKernel {
 public:
  Convolution3x3CPUKernel() = default;
  ~Convolution3x3CPUKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  std::vector<size_t> input_shape_;
  std::vector<size_t> weight_shape_;
  std::vector<size_t> bias_shape_;
  std::vector<size_t> output_shape_;

  ConvParameter conv_param_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_FP32_CONVOLUTION_3X3_H_
