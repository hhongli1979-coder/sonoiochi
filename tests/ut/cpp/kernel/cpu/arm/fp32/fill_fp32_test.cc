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
#include "mindspore/lite/src/backend/arm/opclib/fill.h"

namespace mindspore {

class TestFillTestFp32 : public UT::Common {
 public:
  TestFillTestFp32() = default;
};

TEST_F(TestFillTestFp32, FillTest1) {
  std::vector<int> dims = {1, 2, 3};
  std::vector<float> in = {1.1, -1.1};
  std::vector<float> correct_out = {1.1, 1.1, 1.1, 1.1, 1.1, 1.1};
  auto in_ptr = in.data();
  auto corr_out_ptr = correct_out.data();

  int size = 1 * 2 * 3;
  auto out = new float[size];
  float src_data = in[0];

  Fill(out, size, src_data);
  CompareOutputData(out, corr_out_ptr, size, 0.00001);

  delete[] out;
}

}  // namespace mindspore