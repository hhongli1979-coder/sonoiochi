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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/broadcast_to.h"

namespace mindspore {
class TestBroadcastToFp32 : public UT::Common {
 public:
  TestBroadcastToFp32() = default;
};

TEST_F(TestBroadcastToFp32, BroadcastToTest1) {
  std::vector<float> in = {1, 2, 3, 4};
  std::vector<float> except_out = {1, 2, 3, 4, 1, 2, 3, 4};
  int out_size = in.size() * 2;
  float out[out_size];
  std::vector<int> in_shape = {2, 2};
  std::vector<int> out_shape = {2, 2, 2};
  BroadcastShapeInfo shape_info;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    shape_info.input_shape_[i] = in_shape[i];
  }
  shape_info.input_shape_size_ = in_shape.size();
  for (size_t i = 0; i < out_shape.size(); ++i) {
    shape_info.output_shape_[i] = out_shape[i];
  }
  shape_info.output_shape_size_ = out_shape.size();
  BroadcastTo(in.data(), &shape_info, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}

TEST_F(TestBroadcastToFp32, BroadcastToTest2) {
  std::vector<float> in = {1, 3};
  std::vector<float> except_out = {1, 1, 3, 3, 1, 1, 3, 3};
  int out_size = except_out.size();
  float out[out_size];
  std::vector<int> in_shape = {1, 2, 1};
  std::vector<int> out_shape = {2, 2, 2};
  BroadcastShapeInfo shape_info;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    shape_info.input_shape_[i] = in_shape[i];
  }
  shape_info.input_shape_size_ = in_shape.size();
  for (size_t i = 0; i < out_shape.size(); ++i) {
    shape_info.output_shape_[i] = out_shape[i];
  }
  shape_info.output_shape_size_ = out_shape.size();
  BroadcastTo(in.data(), &shape_info, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}

TEST_F(TestBroadcastToFp32, BroadcastToTest3) {
  std::vector<float> in = {2, 5, 3, 6};
  std::vector<float> except_out = {2, 5, 2, 5, 2, 5, 2, 5, 2, 5, 2, 5,
                                   3, 6, 3, 6, 3, 6, 3, 6, 3, 6, 3, 6};
  int out_size = except_out.size();
  float out[out_size];
  std::vector<int> in_shape = {2, 1, 1, 2};
  std::vector<int> out_shape = {2, 2, 3, 2};
  BroadcastShapeInfo shape_info;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    shape_info.input_shape_[i] = in_shape[i];
  }
  shape_info.input_shape_size_ = in_shape.size();
  for (size_t i = 0; i < out_shape.size(); ++i) {
    shape_info.output_shape_[i] = out_shape[i];
  }
  shape_info.output_shape_size_ = out_shape.size();
  BroadcastTo(in.data(), &shape_info, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}

TEST_F(TestBroadcastToFp32, BroadcastToTest4) {
  std::vector<float> in = {2, 5, 3, 6};
  std::vector<float> except_out = {2, 5, 2, 5, 2, 5, 3, 6, 3, 6, 3, 6,
                                   2, 5, 2, 5, 2, 5, 3, 6, 3, 6, 3, 6};
  int out_size = except_out.size();
  float out[out_size];
  std::vector<int> in_shape = {2, 1, 2};
  std::vector<int> out_shape = {2, 2, 3, 2};
  BroadcastShapeInfo shape_info;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    shape_info.input_shape_[i] = in_shape[i];
  }
  shape_info.input_shape_size_ = in_shape.size();
  for (size_t i = 0; i < out_shape.size(); ++i) {
    shape_info.output_shape_[i] = out_shape[i];
  }
  shape_info.output_shape_size_ = out_shape.size();
  BroadcastTo(in.data(), &shape_info, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}

TEST_F(TestBroadcastToFp32, BroadcastToTest5) {
  std::vector<float> in = {2, 3, 4, 5};
  std::vector<float> except_out = {2, 2, 3, 3, 2, 2, 3, 3, 4, 4, 5, 5, 4, 4, 5, 5};
  int out_size = except_out.size();
  float out[out_size];
  std::vector<int> in_shape = {2, 1, 2, 1};
  std::vector<int> out_shape = {2, 2, 2, 2};
  BroadcastShapeInfo shape_info;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    shape_info.input_shape_[i] = in_shape[i];
  }
  shape_info.input_shape_size_ = in_shape.size();
  for (size_t i = 0; i < out_shape.size(); ++i) {
    shape_info.output_shape_[i] = out_shape[i];
  }
  shape_info.output_shape_size_ = out_shape.size();
  BroadcastTo(in.data(), &shape_info, out);
  std::cout << "out result: ";
  for (int i = 0; i < out_size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  EXPECT_EQ(0, lite::CompareOutputData(out, except_out.data(), out_size));
}
}  // namespace mindspore
