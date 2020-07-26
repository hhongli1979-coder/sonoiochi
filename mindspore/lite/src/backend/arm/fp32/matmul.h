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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_MATMUL_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_MATMUL_H_

#include <vector>
#include "src/lite_kernel.h"
#include "ir/anf.h"
#include "src/backend/arm/opclib/matmul.h"

namespace mindspore::kernel {
class MatmulCPUKernel : public LiteKernel {
 public:
  explicit MatmulCPUKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                           const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
        dim_m_ = dim_n_ = dim_k_ = 0;
    //matmul_param = (MatmulParameter *)parameter;
    matmul_param_ = (MatMulParameter *)parameter;
  };
  ~MatmulCPUKernel() override = default;;

  int Init() override;
  int InferShape();
  int ReSize() override;
  int Run() override;

 private:
  int dim_m_;
  int dim_n_;
  int dim_k_;

  //MatmulParameter *matmul_param;
  MatMulParameter *matmul_param_;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_FP32_MATMUL_H_
