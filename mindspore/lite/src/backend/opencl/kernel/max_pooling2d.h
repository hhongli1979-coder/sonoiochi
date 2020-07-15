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

#ifndef MINDSPORE_LITE_SRC_BACKEND_OPENCL_MAXPOOLING_H_
#define MINDSPORE_LITE_SRC_BACKEND_OPENCL_MAXPOOLING_H_

#include <vector>
#include "ir/anf.h"
#include "src/lite_kernel.h"
#include "src/backend/arm/opclib/pooling.h"
#include "src/runtime/opencl/opencl_runtime.h"

namespace mindspore {
namespace kernel {
class MaxPoolingOpenCLKernel : public LiteKernel {
 public:
  explicit MaxPoolingOpenCLKernel(OpParameter *parameter, const std::vector<tensor::Tensor *> &inputs,
                                       const std::vector<tensor::Tensor *> &outputs)
      : LiteKernel(parameter, inputs, outputs) {
    parameter_ = (PoolingParameter *)parameter;
  };
  ~MaxPoolingOpenCLKernel() override{};
  void InitKernel(const CNodePtr &kernel_node);

  int Init() override;
  int ReSize() override;
  int Run() override;
  int InitBuffer();

 private:
  PoolingParameter *parameter_;
  cl::Kernel kernel_;
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_BACKEND_OPENCL_MAXPOOLING_H_
