#include <iostream>
#include <cstdlib>
#include <vector>
#include <string.h>
#include <limits>
//#include "pack.h"
//#include "convolution_common.h"
//#include "convolution.h"
extern "C" {
void MatrixAdd(float *C, const float *A, const float *B, size_t widthC4, size_t cStride, size_t aStride, size_t bStride,
               size_t height);
}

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

void MNNMatrixAddTest(float *C, const float *A, const float *B, size_t widthC4, size_t cStride, size_t aStride,
                      size_t bStride, size_t height) {
  for (int y = 0; y < height; ++y) {
    auto a = A + aStride * y;
    auto b = B + bStride * y;
    auto c = C + cStride * y;
    for (int x = 0; x < widthC4; ++x) {
      for (int j = 0; j < 4; ++j) {
        c[4 * x + j] = a[4 * x + j] + b[4 * x + j];
      }
    }
  }
}

int main() {
  // 3*8
  size_t h = 3;
  size_t w = 16;
  size_t w4 = w / 4;
  float *a = (float *)malloc(sizeof(float) * h * w);
  float *b = (float *)malloc(sizeof(float) * h * w);

  for (auto i=0;i<h * w;i++) {
      a[i] = i;
      b[i] = i;
  }

  float *c = (float *)malloc(sizeof(float) * h * w);
  float *c2 = (float *)malloc(sizeof(float) * h * w);

  size_t cS = w;
  size_t bS = w;
  size_t aS = w;
  size_t loop = 10000;
  auto t1 = GetTimeUs();
  while (loop-- > 0) {
      MatrixAdd(c, a, b, w4, cS, aS, bS, h);
  }
    auto t2 = GetTimeUs();

  std::cout << "c: " << (t2- t1) / 1000.0 << ",c3:" << c[3] << std::endl;
  loop = 10000;
   t2 = GetTimeUs();
  while (loop-- > 0) {
      MNNMatrixAddTest(c2, a, b, w4, cS, aS, bS, h);
  }
    auto t3 = GetTimeUs();

  std::cout << "mnns: " << (t3 - t2) / 1000.0 << ",c3:" << c2[3] << std::endl;

  std::cout << "" << std::endl;
  return 0;
}
