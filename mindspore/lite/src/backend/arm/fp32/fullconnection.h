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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_FULLCONNECTION_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_FULLCONNECTION_H_

#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "src/backend/arm/opclib/fullconnection.h"

namespace mindspore::kernel {
class FullconnectionCPUKernel : public LiteKernel {
 public:
  explicit FullconnectionCPUKernel(schema::Primitive *primitive, const std::vector<tensor::Tensor *> &inputs,
                                   const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(primitive, inputs, outputs){
          //    fc_param = (FullconnectionParameter *)parameter;
        };
  ~FullconnectionCPUKernel() override {
    free(a_c8_ptr_);
    free(b_r8_ptr_);
    free(c_c8x8_ptr_);
    free(bias_ptr_);
  };

  int InferShape() override;
  int ReSize() override;
  int Run() override;

<<<<<<< HEAD
=======
 private:
  int Init();

 public:
  void InitFcPrarm(const std::vector<tensor::Tensor *> &inputs, const lite::OpDef &opDef);

>>>>>>> 03ed9575055d15a41869f2bacf9304790f16af2b
 private:
  FullconnectionParameter *fc_param;
  float *a_c8_ptr_, *b_r8_ptr_, *c_c8x8_ptr_, *bias_ptr_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_FULLCONNECTION_H_
