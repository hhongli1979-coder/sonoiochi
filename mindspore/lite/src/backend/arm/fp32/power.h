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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_POWER_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_POWER_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/power.h"

namespace mindspore::kernel {
class PowerCPUKernel : public LiteKernel {
 public:
<<<<<<< HEAD
  explicit PowerCPUKernel(OpParameter *param, const std::vector<tensor::Tensor *> &inputs,
                          const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(param, inputs, outputs) {
    auto powerParam = (PowerParameter *)(param);
    power_ = powerParam->power_;
    scale_ = powerParam->scale_;
    shift_ = powerParam->shift_;
  };
=======
  explicit PowerCPUKernel(schema::Primitive *param, const std::vector<tensor::Tensor *> &inputs,
                          const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(param, inputs, outputs) {};//,
        //power_(param->power_),
        //scale_(param->scale_),
        //shift_(param->shift_){};
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  ~PowerCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node);

  int InferShape() override;
  int ReSize() override;
  int Run() override;

 private:
  int Init();

 private:
  float power_;
  float scale_;
  float shift_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_POWER_H_