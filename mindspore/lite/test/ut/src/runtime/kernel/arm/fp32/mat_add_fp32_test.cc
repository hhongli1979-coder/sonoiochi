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
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/common_func.h"

namespace mindspore {

const int USEC = 1000000;
const int MSEC = 1000;
uint64_t GetTimeUs() {
  struct timespec ts = {0, 0};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0;
  }
  // USECS_IN_SEC *NSECS_IN_USEC;
  auto retval = static_cast<uint64_t>((ts.tv_sec * USEC) + (ts.tv_nsec / MSEC));
  return retval;
}

class TestMatArithmeticFp32 : public mindspore::Common {
 public:
  TestMatArithmeticFp32() {}

  void MatrixAddTest(const float *a_ptr, const float *b_ptr, float *dst, size_t a_stride, size_t b_stride,
                     size_t c_stride, size_t row, size_t col) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int a_index = c * a_stride + r * C4NUM;
        int b_index = c * b_stride + r * C4NUM;
        int c_index = c * c_stride + r * C4NUM;
        for (int i = 0; i < C4NUM; i++) {
          dst[c_index + i] = a_ptr[a_index + i] + b_ptr[b_index + i];
        }
      }
    }
    return;
  }

  void MatrixSubTest(const float *a_ptr, const float *b_ptr, float *dst, size_t a_stride, size_t b_stride,
                     size_t c_stride, size_t row, size_t col) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int a_index = c * a_stride + r * C4NUM;
        int b_index = c * b_stride + r * C4NUM;
        int c_index = c * c_stride + r * C4NUM;
        for (int i = 0; i < C4NUM; i++) {
          dst[c_index + i] = a_ptr[a_index + i] - b_ptr[b_index + i];
        }
      }
    }
    return;
  }
};

TEST_F(TestMatArithmeticFp32, MatAdd) {
  // 3*8
  size_t h = 3;
  size_t w = 60;
  size_t w4 = w / 4;
  float *a = (float *)malloc(sizeof(float) * h * w);
  float *b = (float *)malloc(sizeof(float) * h * w);
  for (auto i = 0; i < h * w; i++) {
    a[i] = i;
    b[i] = i;
  }
  float *c = (float *)malloc(sizeof(float) * h * w);
  float *c2 = (float *)malloc(sizeof(float) * h * w);

  size_t cS = w;
  size_t bS = w;
  size_t aS = w;
  size_t loop = 1;
  auto t1 = GetTimeUs();
  while (loop-- > 0) {
    // MNNMatrixAdd(c2,a,b, w4, cS,aS,bS,h);

    MatrixAddTest(a, b, c, aS, bS, cS, w4, h);
  }

  std::cout << "MatrixAddC: " << (GetTimeUs() - t1) / 1000.0 << ", c10: " << c[10] << std::endl;
  loop = 1;
  // c[10] = 0;
  t1 = GetTimeUs();
  while (loop-- > 0) {
    MatrixAdd(a, b, c2, aS, bS, cS, w4, h);
  }
  std::cout << "MatrixAdd: " << (GetTimeUs() - t1) / 1000.0 << ", c10: " << c2[10] << std::endl;
  for (auto i = 0; i < h * w; i++) {
    if (c[i] != c2[i]) {
      std::cout << i << ": c[i] " << c[i] << ": c2[i] " << c2[i] << std::endl;
    }
    EXPECT_NEAR(c[i], c2[i], 0.00001);

    // std::cout << i << ": c[i] " <<  c[i]  << ": c2[i] "  << c2[i]  << std::endl;
  }
  free(a);
  free(b);
  free(c);
  free(c2);
}

TEST_F(TestMatArithmeticFp32, MatSub) {
  // 3*8
  size_t h = 3;
  size_t w = 60;
  size_t w4 = w / 4;
  float *a = (float *)malloc(sizeof(float) * h * w);
  float *b = (float *)malloc(sizeof(float) * h * w);
  for (auto i = 0; i < h * w; i++) {
    a[i] = i;
    b[i] = i;
  }
  float *c = (float *)malloc(sizeof(float) * h * w);
  float *c2 = (float *)malloc(sizeof(float) * h * w);

  size_t cS = w;
  size_t bS = w;
  size_t aS = w;
  size_t loop = 1;
  auto t1 = GetTimeUs();
  while (loop-- > 0) {
    MatrixSubTest(a, b, c, aS, bS, cS, w4, h);
  }

  std::cout << "MatrixAddC: " << (GetTimeUs() - t1) / 1000.0 << ", c10: " << c[10] << std::endl;
  loop = 1;
  // c[10] = 0;
  t1 = GetTimeUs();
  while (loop-- > 0) {
    MatrixSub(a, b, c2, aS, bS, cS, w4, h);
  }
  std::cout << "MatrixAdd: " << (GetTimeUs() - t1) / 1000.0 << ", c10: " << c2[10] << std::endl;
  for (auto i = 0; i < h * w; i++) {
    if (c[i] != c2[i]) {
      std::cout << i << ": c[i] " << c[i] << ": c2[i] " << c2[i] << std::endl;
    }
    EXPECT_NEAR(c[i], c2[i], 0.00001);
  }
  free(a);
  free(b);
  free(c);
  free(c2);
}

}  // namespace mindspore
