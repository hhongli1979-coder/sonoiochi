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
#include <math.h>
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/tools/common/file_utils.h"
#include "mindspore/lite/src/backend/arm/opclib/arithmetic_self.h"

namespace mindspore {

class TestArithmeticSelfTestFp32 : public UT::Common {
 public:
  TestArithmeticSelfTestFp32(){};
};

void CompareOutputData(float *output_data, float *correct_data, int size) {
  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.00001);
  }

}

TEST_F(TestArithmeticSelfTestFp32, AbsTest){
  std::vector<float> in = {13.71383,  8.055829,   6.5845337, -9.25232,  -4.24519,  11.550042,
                           4.0682936, -8.254251,  -2.4522753, 13.641247, -2.365638, -3548.678};
  std::vector<float> except_out = {13.71383,  8.055829,  6.5845337, 9.25232,   4.24519,  11.550042,
                                   4.0682936, 8.254251,  2.4522753, 13.641247, 2.365638, 3548.678};
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();

  int size = 12;
  auto out = new float[size];

  ElementAbs(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, CosTest){
  std::vector<float> in = {-1.2, -1.01, -0.03, 0.0, 1.1, 2.3345, 15, 20.01, 35.1, 31.415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = cos(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];
  ElementCos(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, SinTest){
  std::vector<float> in = {-1.2, -1.01, -0.03, 0.0, 1.1, 2.3345, 15, 20.01, 35.1, 31.415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = sin(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementSin(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, ExpTest){
  std::vector<float> in = {-1.2, -1.01, -0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = exp(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementExp(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, LogTest){
  std::vector<float> in = {11.2, 1.01, 0.03, 100, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = log(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementLog(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, SqrtTest){
  std::vector<float> in = {1.2, 100, 0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = sqrt(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementSqrt(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, RsqrtTest){
  std::vector<float> in = {1.2, 100, 0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = 1.f/sqrt(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementRsqrt(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, SquareTest){
  std::vector<float> in = {-1.2, 100, 0.03, 0.0, -1.1, 2.3345, 15, -20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = in[i] * in[i];
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementSquare(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, LogicalNotTest){
  std::vector<float> in = {-1.2, 100, 0.03, 0.0, -1.1, 2.3345, 15, -20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for(int i=0; i<size; i++){
    except_out[i] = (float)(!((bool)in[i]));
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  ElementLogicalNot(in_ptr, out, size);
  CompareOutputData(out, exc_out_ptr, size);

  delete[] out;
}

}//namespace mindspore