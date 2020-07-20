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
#include "mindspore/lite/src/backend/arm/opclib/where.h"

namespace mindspore {

class TestWhereFp32 : public UT::Common {
 public:
  TestWhereFp32() = default;
};

TEST_F(TestWhereFp32, WhereTest1) {
  bool ind[4] = {true, false, false, true};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1};
  std::vector<float> in2 = {9.2, 1.2, 4.2, 1.2};
  std::vector<float> except_out = {9.2, 1.2, 4.2, 1.1};
  float out[except_out.size()];
  Where(ind, in1.data(), in2.data(), out, 4, in1.size(), in2.size(), except_out.size());
  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
}

TEST_F(TestWhereFp32, WhereTest2) {
  bool ind[1] = {true};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1};
  std::vector<float> in2 = {9.2, 1.2, 4.2, 1.2};
  std::vector<float> except_out = {9.2, 5.2, 4.3, 1.1};
  float out[except_out.size()];
  Where(ind, in1.data(), in2.data(), out, 1, in1.size(), in2.size(), except_out.size());
  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
}

TEST_F(TestWhereFp32, WhereTest3) {
  bool ind[1] = {false};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1};
  std::vector<float> in2 = {9.2, 1.2, 4.2, 1.2};
  std::vector<float> except_out = {9.2, 1.2, 4.2, 1.2};
  float out[except_out.size()];
  Where(ind, in1.data(), in2.data(), out, 1, in1.size(), in2.size(), except_out.size());
  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
}

TEST_F(TestWhereFp32, WhereTest4) {
  bool ind[4] = {true, false, false, true};
  std::vector<float> in1 = {9.2, 5.2, 4.3, 1.1};
  std::vector<float> in2 = {9.1};
  std::vector<float> except_out = {9.2, 9.1, 9.1, 1.1};
  float out[except_out.size()];
  Where(ind, in1.data(), in2.data(), out, 4, in1.size(), in2.size(), except_out.size());
  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
}

TEST_F(TestWhereFp32, WhereTest5) {
  bool ind[4] = {true, false, false, true};
  std::vector<float> in1 = {9.2};
  std::vector<float> in2 = {9.1};
  std::vector<float> except_out = {9.2, 9.1, 9.1, 9.2};
  float out[except_out.size()];
  Where(ind, in1.data(), in2.data(), out, 4, in1.size(), in2.size(), except_out.size());
  CompareOutputData(out, except_out.data(), except_out.size(), 0.000001);
}

}  // namespace mindspore
