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
#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARGMINMAX_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARGMINMAX_H

#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "src/backend/arm/opclib/opclib.h"
#include "src/backend/arm/opclib/arg_min_max.h"

namespace mindspore::kernel {
class ArgMinMaxCPUKernel : public LiteKernel {
 public:
<<<<<<< HEAD
  ArgMinMaxCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                     const std::vector<tensor::Tensor *> &outputs, bool get_max)
      : LiteKernel(parameter, inputs, outputs), get_max_(get_max) {}
=======
  ArgMinMaxCPUKernel(schema::Primitive *primitive, const std::vector<tensor::Tensor *> &inputs,
                     const std::vector<tensor::Tensor *> &outputs, bool get_max)
      : LiteKernel(primitive, inputs, outputs), get_max_(get_max) {}
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b

  ~ArgMinMaxCPUKernel() = default;

  int InferShape() override;
  int ReSize() override { return 0; };
  int Run() override;

<<<<<<< HEAD
=======
 private:
  int Init();

>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
 private:
  int axis_;
  bool get_max_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_ARGMINMAX_H
