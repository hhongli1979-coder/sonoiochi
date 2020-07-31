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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/arithmetic.h"

namespace mindspore {

class CompareTestFp32 : public mindspore::Common {
 public:
  CompareTestFp32() {};
};

TEST_F(CompareTestFp32, LessTest) {
  ArithmeticParameter less_param;
  less_param.ndim_ = 4;
  less_param.in_shape0_[0] = 1;
  less_param.in_shape0_[1] = 1;
  less_param.in_shape0_[2] = 2;
  less_param.in_shape0_[3] = 2;
  
  less_param.in_shape1_[0] = 1;
  less_param.in_shape1_[1] = 1;
  less_param.in_shape1_[2] = 1;
  less_param.in_shape1_[3] = 2;

  less_param.out_shape_[0] = 1;
  less_param.out_shape_[1] = 1;
  less_param.out_shape_[2] = 2;
  less_param.out_shape_[3] = 2;

  std::vector<float> in0 = {1, 2, 3, 4};
  std::vector<float> in1 = {2, 3};
  std::vector<float> correct_out = {1, 1, 0, 0};
  auto correct_out_ptr = correct_out.data();

  int size = 2 * 2;
  float out[size];

  float tile_data0[size];
  float tile_data1[size];
  BroadcastLess(in0.data(), in1.data(), tile_data0, tile_data1, out, size, &less_param);
  std::cout << "output: ";
  for (int i = 0; i < size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(out, correct_out_ptr, size, 0.00001);
}

TEST_F(CompareTestFp32, LessEqualTest) {
  ArithmeticParameter less_param;
  less_param.ndim_ = 4;
  less_param.in_shape0_[0] = 1;
  less_param.in_shape0_[1] = 1;
  less_param.in_shape0_[2] = 2;
  less_param.in_shape0_[3] = 2;
  
  less_param.in_shape1_[0] = 1;
  less_param.in_shape1_[1] = 1;
  less_param.in_shape1_[2] = 1;
  less_param.in_shape1_[3] = 2;

  less_param.out_shape_[0] = 1;
  less_param.out_shape_[1] = 1;
  less_param.out_shape_[2] = 2;
  less_param.out_shape_[3] = 2;

  std::vector<float> in0 = {1, 2, 3, 4};
  std::vector<float> in1 = {3, 2};
  std::vector<float> correct_out = {1, 1, 1, 0};
  auto correct_out_ptr = correct_out.data();

  int size = 2 * 2;
  float out[size];

  float tile_data0[size];
  float tile_data1[size];
  BroadcastLessEqual(in0.data(), in1.data(), tile_data0, tile_data1, out, size, &less_param);
  std::cout << "output: ";
  for (int i = 0; i < size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(out, correct_out_ptr, size, 0.00001);
}

TEST_F(CompareTestFp32, EqualTest) {
  ArithmeticParameter less_param;
  less_param.ndim_ = 4;
  less_param.in_shape0_[0] = 1;
  less_param.in_shape0_[1] = 1;
  less_param.in_shape0_[2] = 2;
  less_param.in_shape0_[3] = 2;
  
  less_param.in_shape1_[0] = 1;
  less_param.in_shape1_[1] = 1;
  less_param.in_shape1_[2] = 1;
  less_param.in_shape1_[3] = 2;

  less_param.out_shape_[0] = 1;
  less_param.out_shape_[1] = 1;
  less_param.out_shape_[2] = 2;
  less_param.out_shape_[3] = 2;

  std::vector<float> in0 = {1, 2, 3, 4};
  std::vector<float> in1 = {3, 2};
  std::vector<float> correct_out = {0, 1, 1, 0};
  auto correct_out_ptr = correct_out.data();

  int size = 2 * 2;
  float out[size];

  float tile_data0[size];
  float tile_data1[size];
  BroadcastEqual(in0.data(), in1.data(), tile_data0, tile_data1, out, size, &less_param);
  std::cout << "output: ";
  for (int i = 0; i < size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(out, correct_out_ptr, size, 0.00001);
}

TEST_F(CompareTestFp32, NotEqualTest) {
  ArithmeticParameter less_param;
  less_param.ndim_ = 4;
  less_param.in_shape0_[0] = 1;
  less_param.in_shape0_[1] = 1;
  less_param.in_shape0_[2] = 2;
  less_param.in_shape0_[3] = 2;
  
  less_param.in_shape1_[0] = 1;
  less_param.in_shape1_[1] = 1;
  less_param.in_shape1_[2] = 1;
  less_param.in_shape1_[3] = 2;

  less_param.out_shape_[0] = 1;
  less_param.out_shape_[1] = 1;
  less_param.out_shape_[2] = 2;
  less_param.out_shape_[3] = 2;

  std::vector<float> in0 = {1, 2, 3, 4};
  std::vector<float> in1 = {3, 2};
  std::vector<float> correct_out = {1, 0, 0, 1};
  auto correct_out_ptr = correct_out.data();

  int size = 2 * 2;
  float out[size];

  float tile_data0[size];
  float tile_data1[size];
  BroadcastNotEqual(in0.data(), in1.data(), tile_data0, tile_data1, out, size, &less_param);
  std::cout << "output: ";
  for (int i = 0; i < size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(out, correct_out_ptr, size, 0.00001);
}

TEST_F(CompareTestFp32, GreaterEqualTest) {
  ArithmeticParameter less_param;
  less_param.ndim_ = 4;
  less_param.in_shape0_[0] = 1;
  less_param.in_shape0_[1] = 1;
  less_param.in_shape0_[2] = 2;
  less_param.in_shape0_[3] = 2;
  
  less_param.in_shape1_[0] = 1;
  less_param.in_shape1_[1] = 1;
  less_param.in_shape1_[2] = 1;
  less_param.in_shape1_[3] = 2;

  less_param.out_shape_[0] = 1;
  less_param.out_shape_[1] = 1;
  less_param.out_shape_[2] = 2;
  less_param.out_shape_[3] = 2;

  std::vector<float> in0 = {1, 2, 3, 4};
  std::vector<float> in1 = {3, 2};
  std::vector<float> correct_out = {0, 1, 1, 1};
  auto correct_out_ptr = correct_out.data();

  int size = 2 * 2;
  float out[size];

  float tile_data0[size];
  float tile_data1[size];
  BroadcastGreaterEqual(in0.data(), in1.data(), tile_data0, tile_data1, out, size, &less_param);
  std::cout << "output: ";
  for (int i = 0; i < size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(out, correct_out_ptr, size, 0.00001);
}

TEST_F(CompareTestFp32, GreaterTest) {
  ArithmeticParameter less_param;
  less_param.ndim_ = 4;
  less_param.in_shape0_[0] = 1;
  less_param.in_shape0_[1] = 1;
  less_param.in_shape0_[2] = 2;
  less_param.in_shape0_[3] = 2;
  
  less_param.in_shape1_[0] = 1;
  less_param.in_shape1_[1] = 1;
  less_param.in_shape1_[2] = 1;
  less_param.in_shape1_[3] = 2;

  less_param.out_shape_[0] = 1;
  less_param.out_shape_[1] = 1;
  less_param.out_shape_[2] = 2;
  less_param.out_shape_[3] = 2;

  std::vector<float> in0 = {1, 2, 3, 4};
  std::vector<float> in1 = {3, 2};
  std::vector<float> correct_out = {0, 0, 0, 1};
  auto correct_out_ptr = correct_out.data();

  int size = 2 * 2;
  float out[size];

  float tile_data0[size];
  float tile_data1[size];
  BroadcastGreater(in0.data(), in1.data(), tile_data0, tile_data1, out, size, &less_param);
  std::cout << "output: ";
  for (int i = 0; i < size; ++i) {
    std::cout << out[i] << " ";
  }
  std::cout << "\n";
  CompareOutputData(out, correct_out_ptr, size, 0.00001);
}
}  // namespace mindspore
