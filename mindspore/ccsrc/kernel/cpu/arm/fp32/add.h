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
#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ADD_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ADD_H

#include <vector>
#include "kernel/cpu/arm/lite_kernel.h"
#include "kernel/cpu/arm/optimized/optimized_op.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"

namespace mindspore::kernel {

struct AddParameter : public kernel::cpu::arm::OpParameter {};

class AddCPUKernel : public cpu::arm::LiteKernelMod {
 public:
  explicit AddCPUKernel(AddParameter *parameter) : cpu::arm::LiteKernelMod(parameter){};
  ~AddCPUKernel() override {
    delete output_shape_;
    free(input_sizes_);
    for (size_t i = 0; i < input_num_; i++) {
      free(*(input_shapes_ + i));
    }
  };
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx){};
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    return false;
  };
  int Init(const std::vector<const tensor::Tensor *> &inputs,
           const std::vector<const tensor::Tensor *> &outputs) override;
  int InferShape() override ;
  int ReSize() override ;
  void Run() override ;

 private:
  uint8_t data_shape_{0};
  int *input_sizes_{};
  int **input_shapes_{};
  int *output_shape_{};
  int axis_;
  size_t input_num_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_ADD_H
