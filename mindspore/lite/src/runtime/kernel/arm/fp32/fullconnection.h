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

#include <vector>
#include "src/lite_kernel.h"

#include "schema/model_generated.h"
#include "src/kernel_registry.h"
#include "include/errorcode.h"
#include "src/runtime/kernel/arm/opclib/fp32/matmul.h"

namespace mindspore::kernel {
class FullconnectionCPUKernel : public LiteKernel {
 public:
  FullconnectionCPUKernel(OpParameter *parameter, const std::vector<lite::tensor::Tensor *> &inputs,
                          const std::vector<lite::tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
    fc_param_ = (MatMulParameter *)opParameter;
  };
  ~FullconnectionCPUKernel() override {
    free(a_c8_ptr_);
    free(b_r8_ptr_);
    free(c_c8x8_ptr_);
    free(bias_ptr_);
  };

  int Init() override;
  int ReSize() override;
  int Run() override;

 private:
  MatMulParameter *fc_param_;
  float *a_c8_ptr_, *b_r8_ptr_, *c_c8x8_ptr_, *bias_ptr_;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_FULLCONNECTION_H_
