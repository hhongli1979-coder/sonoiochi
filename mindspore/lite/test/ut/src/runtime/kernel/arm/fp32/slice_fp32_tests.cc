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
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/slice.h"
#include "mindspore/lite/src/ops/ops.h"

namespace mindspore {
class TestSliceFp32 : public mindspore::Common {
 public:
  TestSliceFp32() = default;
};

TEST_F(TestSliceFp32, SliceTest1) {
  std::vector<float> in = {1, 1, 2, 2, 3, 3, 4, 4};
  std::vector<float> except_out = {3, 3, 4, 4};
  int out_size = except_out.size();
  float out[out_size];

  SliceParameter slice_param;
  slice_param.begin_[0] = 1;
  slice_param.begin_[1] = 0;
  slice_param.begin_[2] = 0;
  slice_param.size_[0] = 1;
  slice_param.size_[1] = -1;
  slice_param.size_[2] = -1;
  slice_param.param_length_ = 3;
  slice_param.shape_[0] = 2;
  slice_param.shape_[1] = 2;
  slice_param.shape_[2] = 2;

  DoSlice(in.data(), &slice_param, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}

TEST_F(TestSliceFp32, SliceTest2) {
  std::vector<float> in = {1, 1, 2, 2, 3, 3, 4, 4};
  std::vector<float> except_out = {3};
  int out_size = except_out.size();
  float out[out_size];

  SliceParameter slice_param;
  slice_param.begin_[0] = 1;
  slice_param.begin_[1] = 0;
  slice_param.begin_[2] = 0;
  slice_param.size_[0] = 1;
  slice_param.size_[1] = 1;
  slice_param.size_[2] = 1;
  slice_param.param_length_ = 3;
  slice_param.shape_[0] = 2;
  slice_param.shape_[1] = 2;
  slice_param.shape_[2] = 2;

  DoSlice(in.data(), &slice_param, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}
}  // namespace mindspore
