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
#include <memory>
#include "common/common_test.h"
#include "mindspore/lite/src/backend/arm/opclib/reverse.h"

namespace mindspore {
class TestReverseFp32 : public UT::Common {
 public:
  TestReverseFp32(){};
};

TEST_F(TestReverseFp32, ReverseTest1) {
  auto rev_param = new ReverseParameter();
  rev_param->num_axis_ = 1;
  rev_param->axis_[0] = 1;

  std::vector<int> in_shape = {1, 2, 2, 3};
  std::vector<int> incount = {2};
  std::vector<int> outcount = {1};

  int in_rank = 4;
  std::vector<float> in = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  auto in_ptr = in.data();
  std::vector<float> correct_out = {7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6};  //{10,11,12,7,8,9,4,5,6,1,2,3};
  auto correct_out_ptr = correct_out.data();

  int size = 1 * 2 * 2 * 3;
  auto out = new float[size];
  auto tmp = new float[size];

  std::vector<int> strides = {6};
  Reverse(in_ptr, incount.data(), outcount.data(), tmp, strides.data(), out, size * sizeof(float), rev_param);
  CompareOutputData(out, correct_out_ptr, size, 0.00001);

  delete[] out;
  delete[] tmp;
  delete rev_param;
}

TEST_F(TestReverseFp32, ReverseTest2) {
  auto rev_param = new ReverseParameter();
  rev_param->num_axis_ = 2;
  rev_param->axis_[0] = 1;
  rev_param->axis_[1] = 2;

  std::vector<int> in_shape = {1, 2, 2, 3};
  std::vector<int> incount = {2, 2};
  std::vector<int> outcount = {1, 2};
  int in_rank = 4;
  std::vector<float> in = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  auto in_ptr = in.data();
  std::vector<float> correct_out = {10, 11, 12, 7, 8, 9, 4, 5, 6, 1, 2, 3};
  auto correct_out_ptr = correct_out.data();

  int size = 1 * 2 * 2 * 3;
  auto out = new float[size];
  auto tmp = new float[size];
  std::vector<int> strides = {6, 3};

  Reverse(in_ptr, incount.data(), outcount.data(), tmp, strides.data(), out, size * sizeof(float), rev_param);
  CompareOutputData(out, correct_out_ptr, size, 0.00001);

  delete[] out;
  delete[] tmp;
  delete rev_param;
}
}  // namespace mindspore