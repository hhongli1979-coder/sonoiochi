/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_TEST_UT_UTILS_TEST_KERNEL_H_
#define MINDSPORE_LITE_TEST_UT_UTILS_TEST_KERNEL_H_

#include "include/api/kernel.h"
#include "infer/tensor.h"

namespace mindspore {
/**
 * Some simple kernels for testcases
 */
class TestArithmeticKernel : public api::Kernel {
 public:
  virtual ~TestArithmeticKernel() = default;
  int Prepare() override;

  virtual int Execute() override;

  int ReSize() override;

  void set_inputs(std::vector<infer::abstract::Tensor *> inputs) { this->inputs_ = inputs; }

  void set_outputs(std::vector<infer::abstract::Tensor *> outputs) { this->outputs_ = outputs; }

 protected:
  std::vector<infer::abstract::Tensor *> inputs_;
  std::vector<infer::abstract::Tensor *> outputs_;
}

class TestAddKernel : public TestArithmeticKernel {
 public:
  TestAddKernel() = default;
  ~TestAddKernel() = default;

  int Execute() override;
};

class TestSubKernel : public TestArithmeticKernel {
 public:
  TestSubKernel() = default;
  ~TestSubKernel() = default;

  int Execute() override;
};

class TestMulKernel : public TestArithmeticKernel {
 public:
  TestMulKernel() = default;
  ~TestMulKernel() = default;

  int Execute() override;
};

class TestDivKernel : public TestArithmeticKernel {
 public:
  TestMulKernel() = default;
  ~TestMulKernel() = default;

  int Execute() override;
};
}  // namespace mindspore
#endif
