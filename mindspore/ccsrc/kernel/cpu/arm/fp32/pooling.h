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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_POOLING_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_POOLING_H

#include "kernel/cpu/arm/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "kernel/cpu/arm/opclib/opclib.h"

namespace mindspore::kernel {
using mindspore::lite::FmkType;
using mindspore::lite::PadMode;
using mindspore::lite::PoolMode;
using mindspore::lite::QuantType;
using mindspore::lite::RoundMode;

class PoolingCPUKernel : public LiteKernelMod {
 public:
  explicit PoolingCPUKernel(PoolingParameter *parameter) : LiteKernelMod(){};
  ~PoolingCPUKernel() override = default;

  int TfPadding(int input_w, int input_h, int &output_w, int &output_h);
  int CaffePadding(int input_w, int input_h, int &output_w, int &output_h);
  int OnnxPadding(int input_w, int input_h, int &output_w, int &output_h);

  int Init(const std::vector<tensor::Tensor *> &inputs, const std::vector<tensor::Tensor *> &outputs) override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  uint8_t data_shape_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_FP32_POOLING_H
