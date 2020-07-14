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
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/common/file_utils.h"
#include "mindspore/lite/src/backend/arm/opclib/pad.h"

namespace mindspore {

  class TestPadFp32 : public UT::Common {
  public:
    TestPadFp32() = default;
  };

TEST_F(TestPadFp32, PadTest1) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 3, 4};
  std::vector<int> paddings = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> expect = {1.0, 2.0, 3.0, 4.0,
                               5.0, 6.0, 7.0, 8.0,
                               9.0, 10.0, 11.0, 12.0};
  int output_size = 12;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest2) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 3, 8};
  std::vector<int> paddings = {0, 0, 0, 0, 0, 0, 0, 4};
  std::vector<float> expect = {1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0,
                             5.0, 6.0, 7.0, 8.0, 0.0, 0.0, 0.0, 0.0,
                             9.0, 10.0, 11.0, 12.0, 0.0, 0.0, 0.0, 0.0};
  int output_size = 24;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest3) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 3, 8};
  std::vector<int> paddings = {0, 0, 0, 0, 0, 0, 4, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0,
                               0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0,
                               0.0, 0.0, 0.0, 0.0, 9.0, 10.0, 11.0, 12.0};
  int output_size = 24;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest4) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 3, 8};
  std::vector<int> paddings = {0, 0, 0, 0, 0, 0, 2, 2};
  std::vector<float> expect = {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0,
                               0.0, 0.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0,
                               0.0, 0.0, 9.0, 10.0, 11.0, 12.0, 0.0, 0.0};
  int output_size = 24;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest5) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 6, 4};
  std::vector<int> paddings = {0, 0, 0, 0, 0, 3, 0, 0};
  std::vector<float> expect = {1.0, 2.0, 3.0, 4.0,
                               5.0, 6.0, 7.0, 8.0,
                               9.0, 10.0, 11.0, 12.0,
                               0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0};
  int output_size = 24;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest6) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 6, 4};
  std::vector<int> paddings = {0, 0, 0, 0, 3, 0, 0, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0,
                               1.0, 2.0, 3.0, 4.0,
                               5.0, 6.0, 7.0, 8.0,
                               9.0, 10.0, 11.0, 12.0};
  int output_size = 24;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest7) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 1, 6, 4};
  std::vector<int> paddings = {0, 0, 0, 0, 1, 2, 0, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0,
                               1.0, 2.0, 3.0, 4.0,
                               5.0, 6.0, 7.0, 8.0,
                               9.0, 10.0, 11.0, 12.0,
                               0.0, 0.0, 0.0, 0.0,
                               0.0, 0.0, 0.0, 0.0};
  int output_size = 24;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest8) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 4, 3, 4};
  std::vector<int> paddings = {0, 0, 0, 3, 0, 0, 0, 0};
  std::vector<float> expect = {1.0, 2.0, 3.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 10.0, 11.0, 12.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0};
  int output_size = 48;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest9) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 4, 3, 4};
  std::vector<int> paddings = {0, 0, 3, 0, 0, 0, 0, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             1.0, 2.0, 3.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 10.0, 11.0, 12.0};
  int output_size = 48;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest10) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {1, 4, 3, 4};
  std::vector<int> paddings = {0, 0, 1, 2, 0, 0, 0, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             1.0, 2.0, 3.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 10.0, 11.0, 12.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0};
  int output_size = 48;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest11) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {4, 1, 3, 4};
  std::vector<int> paddings = {0, 3, 0, 0, 0, 0, 0, 0};
  std::vector<float> expect = {1.0, 2.0, 3.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 10.0, 11.0, 12.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0};
  int output_size = 48;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest12) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {4, 1, 3, 4};
  std::vector<int> paddings = {3, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             1.0, 2.0, 3.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 10.0, 11.0, 12.0};
  int output_size = 48;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest13) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {4, 1, 3, 4};
  std::vector<int> paddings = {1, 2, 0, 0, 0, 0, 0, 0};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             1.0, 2.0, 3.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 10.0, 11.0, 12.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0};
  int output_size = 48;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}

TEST_F(TestPadFp32, PadTest14) {
  std::vector<float> input = {1.0, 2.0, 3.0, 4.0,
                              5.0, 6.0, 7.0, 8.0,
                              9.0, 10.0, 11.0, 12.0};
  std::vector<int> input_shape = {1, 1, 3, 4};
  std::vector<int> output_shape = {3, 3, 6, 8};
  std::vector<int> paddings = {1, 1, 1, 1, 1, 2, 2, 2};
  std::vector<float> expect = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0,
                             0.0, 0.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0,
                             0.0, 0.0, 9.0, 10.0, 11.0, 12.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  int output_size = 432;
  std::vector<float> output(output_size, 0.0);
  Pad(input.data(), output.data(), input_shape.data(), output_shape.data(), output_size, paddings.data());
  CompareOutputData(output.data(), expect.data(), output_size, 1e-6);
}
}  // namespace mindspore
