/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_PAD_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_PAD_H

#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/opclib/pad.h"

namespace mindspore::kernel {
class PadCPUKernel : public LiteKernel {
 public:
  PadCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
               const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
    auto param = (PadParameter *)parameter;
    MS_EXCEPTION_IF_NULL(param);
    for (int i = 0; i < kPaddingSize; i++) {
      paddings_.push_back(param->paddings[i]);
    }
    paddings_size_ = param->ori_size_;
  }

  ~PadCPUKernel() = default;

  int Init() override;
  int InferShape();
  int ReSize() override { return 0; };
  int Run() override;

 private:
  std::vector<int> paddings_;
  std::vector<int> output_shape_;
  size_t paddings_size_;
  size_t output_size_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_PAD_H
