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
#include "mindspore/lite/src/backend/arm/common/common_func.h"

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

void MatrixAddC(float *C, const float *A, const float *B, size_t width, size_t cStride, size_t aStride, size_t bStride,
                size_t height) {
  for (int y = 0; y < height; ++y) {
    auto a = A + aStride * y;
    auto b = B + bStride * y;
    auto c = C + cStride * y;
    for (int x = 0; x < width; ++x) {
      c[x] = a[x] + b[x];
    }
  }
}

class TestMatAddFp32 : public UT::Common {
 public:
  TestMatAddFp32() {}
};

TEST_F(TestMatAddFp32, MatAdd) {
  // 3*8
  size_t h = 3;
  size_t w = 19;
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
  size_t loop = 1000;
  auto t1 = GetTimeUs();
  while (loop-- > 0) {
    MatrixAddC(c, a, b, w, cS, aS, bS, h);
  }

  std::cout << "MatrixAddC: " << (GetTimeUs() - t1) / 1000.0 << ", c10: " << c[10] << std::endl;
  loop = 1000;
  // c[10] = 0;
  t1 = GetTimeUs();
  while (loop-- > 0) {
    MatrixAdd(a, b, c2, aS, bS, cS, w, h);
  }
  std::cout << "MatrixAdd: " << (GetTimeUs() - t1) / 1000.0 << ", c10: " << c2[10] << std::endl;
  for (auto i = 0; i < h * w; i++) {
    // std::cout << i << ": c[i] " <<  c[i]  << ": c2[i] "  << c2[i]  << std::endl;
    EXPECT_EQ(c[i], c2[i]);
  }
  free(a);
  free(b);
  free(c);
  free(c2);
}
}  // namespace mindspore
