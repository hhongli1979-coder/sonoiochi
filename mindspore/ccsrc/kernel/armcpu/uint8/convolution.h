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

#ifndef MINDSPORE_CCSRC_KERNEL_ARMCPU_UINT8_CONVOLUTION_H_
#define MINDSPORE_CCSRC_KERNEL_ARMCPU_UINT8_CONVOLUTION_H_

#include <vector>
#include "kernel/armcpu/armcpu_kernel.h"
#include "kernel/armcpu/common/convolution_base.h"
#include "kernel/armcpu/common/quantize.h"

namespace mindspore {
namespace kernel {
class ConvolutionUint8ARMCPUKernel : public ARMCPUKernel {
 public:
  ConvolutionUint8ARMCPUKernel() = default;
  ~ConvolutionUint8ARMCPUKernel() override = default;
  void InitKernel(const CNodePtr &kernel_node) override;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs) override;

 private:
  uint8_t data_shape_{0};
  std::vector<size_t> input_shape_;
  std::vector<size_t> weight_shape_;
  std::vector<size_t> bias_shape_;
  std::vector<size_t> output_shape_;

  ConvParameter *conv_param_;
  Im2ColParameter *im2col_param_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_UINT8_CONVOLUTION_H_
