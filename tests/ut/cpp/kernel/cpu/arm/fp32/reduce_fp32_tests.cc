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
#include "common/common_test.h"
#include "mindspore/lite/src/backend/arm/opclib/reduce.h"

namespace mindspore {

class TestReduceFp32 : public UT::Common {
 public:
  TestReduceFp32(){};
};

void CompareReduceOutput(float *output_data, float *correct_data, int size) {
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << ", ";
  }
  std::cout << std::endl;

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    error = (abs > 0.00001) ? (error + abs) : (error);
  }
  error /= size;
  if (error > 0.0001) {
    printf("%f\n", error);
    EXPECT_EQ(0, 1);
  }
}

TEST_F(TestReduceFp32, mean) {
  /* 1x10x5x3 NHWC */
  std::vector<float> in = {
    -6.8705225,  18.785519,  4.738136,   5.2003164,  18.693192,  10.478849,   13.207816,  14.547525,    -2.463245,
    16.373732,   10.386665,  5.250492,   0.67944604, 14.005342,  8.292553,    15.941206,  16.350254,    16.360395,
    18.126734,   -4.8542986, -0.3277349, 15.816879,  16.86696,   1.1949161,   -6.658995,  -0.014035196, 16.676104,
    -7.6241946,  5.83895,    -8.299742,  14.133207,  13.8428,    11.106468,   6.927599,   -5.6729045,   -6.5794816,
    -9.246338,   -5.7729225, 9.024851,   -4.872414,  -2.2975183, -0.76450616, -5.4518366, -8.277266,    17.256409,
    -0.41470215, 16.584229,  18.864355,  -7.4006686, -1.6687067, 1.3875927,   1.5492362,  14.019171,    17.681232,
    8.770207,    12.966381,  -3.3867195, 18.241564,  3.5370095,  7.9451923,   17.953627,  12.967366,    9.770235,
    -2.2768784,  19.870277,  4.719598,   -1.8413687, 5.7658663,  -9.402969,   -3.613719,  19.73196,     -5.1422944,
    8.5522995,   0.41166475, 19.968338,  16.388521,  -8.993491,  -1.6753229,  -0.8959011, 19.804018,    9.556703,
    11.877108,   1.9861683,  11.876743,  11.322631,  19.62405,   -7.3637986,  17.520271,  -4.057707,    14.288376,
    3.4197667,   10.004375,  -3.1984189, 16.530779,  8.296005,   16.56508,    11.252512,  14.057785,    -3.6979437,
    0.9105496,   5.391351,   -1.2530612, 15.655845,  -5.6026735, 10.146773,   13.057028,  -6.82283,     -1.3958887,
    12.198433,   0.31179556, -1.3085229, 2.5260427,  11.089186,  17.756346,   7.26831,    -4.0474997,   -9.48303,
    2.4649549,   -2.5060132, 11.174198,  7.1929193,  0.2755303,  5.09305,     6.9123707,  -0.33094317,  10.978143,
    2.8391354,   -9.711816,  10.943332,  11.313605,  16.508589,  -0.98405874, 19.56895,   3.4000857,    15.187727,
    12.16866,    18.936277,  -9.407921,  17.087927,  -4.343323,  -0.75818324, 5.8866625,  17.818565,    18.874617,
    3.798477,    -6.8831224, 18.47383,   7.504647,   -1.527123,  14.116447};
  auto in_ptr = in.data();
  std::vector<float> correct = {9.296971, 9.193004,  5.025509, 7.241071,  5.010511,  4.4712043, 5.3867683, 8.0666485,
                                7.178788, 4.4612384, 7.136682, 1.2022958, 7.7111945, 0.5222269, 11.0076275};
  auto correct_ptr = correct.data();

//  auto  = new BiasParameter();
  size_t size = 1 * 5 * 3;
  auto out = new float[size];
  //    kernel::biasadd(in_ptr, bias_ptr, out, size, bias.size());
  // CompareReduceOutput(out, correct_ptr, size);

  delete[] out;
//  delete bias_param;
}

TEST_F(TestReduceFp32, mean2) {
  float input_data[24] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                          9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
                          17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  int input_shape[4] = {2, 2, 3, 2};
  float output_data[4] = {0};
  int output_shape[4] = {2, 1, 1, 2};
  int input_iter[4] = {0};
  int axes[2] = {1, 2};
  float label[4] = {6, 7, 18, 19};
  ReduceMeanByAxes(input_data, input_iter, input_shape, 4, axes, 2, output_data, output_shape, 4);

  CompareReduceOutput(output_data, label, 4);
}


}  // namespace mindspore
