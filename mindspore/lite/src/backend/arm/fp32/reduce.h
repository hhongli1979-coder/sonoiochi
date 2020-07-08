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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_REDUCE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_REDUCE_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/reduce.h"

namespace mindspore::kernel {
class ReduceCPUKernel : public LiteKernel {
 public:
<<<<<<< HEAD
  explicit ReduceCPUKernel(OpParameter *param, const std::vector<tensor::Tensor *> &inputs,
                           const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(param, inputs, outputs) {
    auto reduceParam = (ReduceParameter *)(param);
    keep_dims_ = reduceParam->keep_dims_;
    num_axes_ = reduceParam->num_axes_;
    mode_ = reduceParam->mode_;
    memcpy(axes_, reduceParam->axes_, sizeof(reduceParam->axes_));
  };
=======
  explicit ReduceCPUKernel(schema::Primitive *param, const std::vector<tensor::Tensor *> &inputs,
                           const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(param, inputs, outputs){};  //,
                                               // keep_dims_(param->keep_dims_),
                                               // num_axes_(param->num_axes_),
                                               // mode_(param->mode_) {
  // memcpy(axes_, param->axes_, sizeof(param->axes_));
  //};
>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
  ~ReduceCPUKernel() override{};
  void InitKernel(const CNodePtr &kernel_node);

  int InferShape() override;
  int ReSize() override;
  int Run() override;
  void ReduceMean();

 private:
  int Init();

 private:
  bool keep_dims_;
  int axes_[8];
  int num_axes_;
  int mode_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_REDUCE_H_