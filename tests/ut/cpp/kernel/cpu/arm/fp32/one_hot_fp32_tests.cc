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
#include <iostream>
#include <vector>
#include "common/common_test.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/one_hot.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {

class TestOneHotFp32 : public UT::Common {
 public:
  TestOneHotFp32() = default;
  void SetUp();
  void TearDown();

 public:
  int tid = 0;
  int thread_num = 1;
  float err_tol = 1e-5;
  int axis = -1;
  int depth = 4;
  float on_value = 1.0;
  float off_value = 0.0;
  OneHotParameter *param;
};

void TestOneHotFp32::SetUp() {
  param = new (std::nothrow) OneHotParameter();
  if (param == nullptr) {
    MS_LOG(ERROR) << "new OneHotParameter failed!";
  }
  param->depth_ = depth;
  param->on_value_ = on_value;
  param->off_value_ = off_value;
}

void TestOneHotFp32::TearDown() {
  MS_LOG(ERROR) << "TEAR DOWN";
  if (param != nullptr) {
    delete (param);
    param = nullptr;
  }
}

// indices 2*3, axis -1, depth 4, single thread
TEST_F(TestOneHotFp32, OneHotTest1) {
  int indices[6] = {0, 1, 2, 2, 3, 3};
  int output_size = 24;
  int outer_size = 6;
  int inner_size = 1;
  param->outer_size_ = outer_size;
  param->inner_size_ = inner_size;
  std::vector<float> output(output_size);
  OneHot(indices, output.data(), param, tid, thread_num);

  std::vector<float> expect = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                               0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  CompareOutputData(output.data(), expect.data(), output_size, err_tol);
}

// indices 2*3, axis -1, depth 4, multi thread 2
TEST_F(TestOneHotFp32, OneHotTest2) {
  int indices[6] = {0, 1, 2, 2, 3, 3};
  int output_size = 24;
  int outer_size = 6;
  int inner_size = 1;
  param->outer_size_ = outer_size;
  param->inner_size_ = inner_size;
  std::vector<float> output(output_size);
  thread_num = 2;
  tid = 0;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 1;
  OneHot(indices, output.data(), param, tid, thread_num);

  std::vector<float> expect = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                               0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  CompareOutputData(output.data(), expect.data(), output_size, err_tol);
}

// indices 2*3, axis -1, depth 4, multi thread 4
TEST_F(TestOneHotFp32, OneHotTest3) {
  int indices[6] = {0, 1, 2, 2, 3, 3};
  int output_size = 24;
  int outer_size = 6;
  int inner_size = 1;
  param->outer_size_ = outer_size;
  param->inner_size_ = inner_size;
  std::vector<float> output(output_size);
  thread_num = 4;
  tid = 0;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 1;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 2;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 3;
  OneHot(indices, output.data(), param, tid, thread_num);

  std::vector<float> expect = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                               0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  CompareOutputData(output.data(), expect.data(), output_size, err_tol);
}

// indices 2*3, axis 1, depth 4, single thread
TEST_F(TestOneHotFp32, OneHotTest4) {
  int indices[6] = {0, 1, 2, 2, 3, 3};
  int output_size = 24;
  int outer_size = 2;
  int inner_size = 3;
  param->outer_size_ = outer_size;
  param->inner_size_ = inner_size;
  std::vector<float> output(output_size);
  OneHot(indices, output.data(), param, tid, thread_num);

  std::vector<float> expect = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0};
  CompareOutputData(output.data(), expect.data(), output_size, err_tol);
}

// indices 2*3, axis 1, depth 4, multi thread 2
TEST_F(TestOneHotFp32, OneHotTest5) {
  int indices[6] = {0, 1, 2, 2, 3, 3};
  int output_size = 24;
  int outer_size = 2;
  int inner_size = 3;
  param->outer_size_ = outer_size;
  param->inner_size_ = inner_size;
  std::vector<float> output(output_size);
  thread_num = 2;
  tid = 0;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 1;
  OneHot(indices, output.data(), param, tid, thread_num);

  std::vector<float> expect = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0};
  CompareOutputData(output.data(), expect.data(), output_size, err_tol);
}

// indices 2*3, axis 1, depth 4, multi thread 4
TEST_F(TestOneHotFp32, OneHotTest6) {
  int indices[6] = {0, 1, 2, 2, 3, 3};
  int output_size = 24;
  int outer_size = 2;
  int inner_size = 3;
  param->outer_size_ = outer_size;
  param->inner_size_ = inner_size;
  std::vector<float> output(output_size);
  thread_num = 4;
  tid = 0;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 1;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 2;
  OneHot(indices, output.data(), param, tid, thread_num);
  tid = 3;
  OneHot(indices, output.data(), param, tid, thread_num);

  std::vector<float> expect = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0};
  CompareOutputData(output.data(), expect.data(), output_size, err_tol);
}
}  // namespace mindspore