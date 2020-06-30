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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ACTIVATION_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ACTIVATION_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/activation.h"

namespace mindspore::kernel {
class ActivationCPUKernel : public LiteKernelMod {
 public:
  explicit ActivationCPUKernel(ActivationParameter *param, const std::vector<tensor::Tensor *> &inputs,
                               const std::vector<tensor::Tensor *> &outputs)
      : LiteKernelMod((OpParameter *)param, inputs, outputs), type_(param->type_), alpha_(param->alpha_){};
  ~ActivationCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node, MsContext ctx);

  int Init() override;
  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  int type_;
  float alpha_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ACTIVATION_H_