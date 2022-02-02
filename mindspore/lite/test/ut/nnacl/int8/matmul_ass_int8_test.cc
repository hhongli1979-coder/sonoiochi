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

#include <cstdint>
#include <cstddef>
#include <memory>
#include <cstring>
#include <iostream>
#include <cmath>
#include "common/common_test.h"
#include "mindspore/ccsrc/backend/kernel_compiler/cpu/nnacl/assembly/opt/assembly.h"
namespace mindspore {

class DynamicMatmulTest : public mindspore::CommonTest {
 public:
  DynamicMatmulTest() {}
};

void MatMul(const int8_t *a, const int8_t *b, float *tmp_value, int r4div, int c16div, int deep4) {
  for (; deep4 > 0; deep4 -= 4) {
    int8_t a_vec[4][4];
    int8_t b_vec[16][4];
    memcpy(a_vec, a + r4div * deep4 * 4 + deep4 * 4, 4 * 4);
    memcpy(b_vec, b + c16div * deep4 * 16 + deep4 * 16, 4 * 16);
    for (int col_i = 0; col_i < 16; ++col_i) {
      for (int row_j = 0; row_j < 4; ++row_j) {
        int index = col_i * 4 + row_j;
        tmp_value[index] += a_vec[row_j][0] * b_vec[col_i][0] + a_vec[row_j][1] * b_vec[col_i][1] +
                            a_vec[row_j][2] * b_vec[col_i][2] + a_vec[row_j][3] * b_vec[col_i][3];
      }
    }
  }
}

// void DynamicMatmul4x16(const int8_t *a, const int8_t *b, const float *bias, float *dst, int row, int col, int deep4,
//                       size_t stride, float input_scale, const float *filter_scale, bool filter_per_channel) {
//  /* *
//   * row4x4-major * row4x16-major => (int8)row-major
//   * support activation per-layer symmetric && weight per-layer/per-channel symmetric
//   * */
//  double multi_scales[16];
//  if (filter_per_channel) {
//    for (size_t i = 0; i < 16; i++) {
//      multi_scales[i] = filter_scale[i] * input_scale;
//    }
//  } else {
//    for (size_t i = 0; i < 16; i++) {
//      multi_scales[i] = filter_scale[0] * input_scale;
//    }
//  }
//
//  for (int r = 0; r < row / 4; ++r) {
//    for (int c = 0; c < col / 16; ++c) {
//      int r4div = r;
//      int c16div = c;
//      int32_t tmp_value[16 * 4];
//      memset(tmp_value, 0, sizeof(tmp_value));
//
//      //      int32_t *tmp_value = nullptr;
//      //      memset(tmp_value, 0, sizeof(tmp_value));
////      MatMul(a, b, tmp_value, r4div, c16div, deep4);
//
//      float result_value[4 * 16];
//      for (int col_i = 0; col_i < 16; ++col_i) {
//        float tmp_bias = 0;
//        if (bias != NULL) {
//          tmp_bias = bias[col_i];
//        }
//        double multi_scale = multi_scales[c * 16 + col_i];
//        for (int row_j = 0; row_j < 4; ++row_j) {
//          result_value[col_i * 4 + row_j] = multi_scale * tmp_value[col_i * 4 + row_j] + tmp_bias;
//        }
//      }
//
//      for (int col_i = 0; col_i < 16; ++col_i) {
//        size_t begin_index = r * stride + c * 16 + col_i;
//        for (int row_j = 0; row_j < 4; ++row_j) {
//          size_t out_index = begin_index + row_j * stride;
//          dst[out_index] = result_value[col_i * 4 + row_j];
//        }
//      }
//    }
//  }
//  return;
//}

TEST_F(DynamicMatmulTest, 4x16) {
  int8_t a[4 * 4] = {0, 8, 17, 25, 34, 42, 51, 59, 68, 76, 85, 93, 102, 110, 119, 127};
  int8_t b[4 * 16] = {0,  42,  85, 127, 3,  44,  86, 127, 5,  46,  86, 127, 7,  47,  87, 127, 10, 49,  88, 127, 12, 50,
                      89, 127, 14, 52,  89, 127, 16, 53,  90, 127, 18, 54,  91, 127, 20, 56,  91, 127, 22, 57,  92, 127,
                      24, 58,  93, 127, 25, 59,  93, 127, 27, 60,  94, 127, 29, 61,  94, 127, 30, 62,  95, 127};
  float out[16 * 4];
  //  printf("%d,%d,%f", a[0], b[0], out[0]);
  float multi_scales[16] = {
    0.0483719, 0.0493797, 0.0503874, 0.0513951, 0.0524029, 0.0534106, 0.0544184, 0.0554261,
    0.0564339, 0.0574416, 0.0584494, 0.0594571, 0.0604649, 0.0614726, 0.0624804, 0.0634881,
  };
  float bias[16] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
  };
  MatMulAssembly(a, b, out, 1, 4, 4, multi_scales, bias);
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 4; ++j) {
      printf("%f ", out[i * 4 + j]);
    }
    printf("\n");
  }
}
}  // namespace mindspore
