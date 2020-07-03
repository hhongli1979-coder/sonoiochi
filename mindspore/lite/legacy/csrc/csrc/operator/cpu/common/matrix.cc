/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#define __STDC_FORMAT_MACROS
#include <inttypes.h>
#undef __STDC_FORMAT_MACROS
#include <cinclude/errorcode.h>
#include "math.h"
#include "common_c/mslog.h"
#include "csrc/operator/cpu/common/matrix.h"

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif

namespace mindspore {
namespace predict_c {
int Matrix::Multi(Tensor *C, Tensor *A, Tensor *B) {
  MS_ASSERT(A != nullptr);
  MS_ASSERT(B != nullptr);
  MS_ASSERT(C != nullptr);

  if (A->GetNDim() != 2 || B->GetNDim() != 2 || C->GetNDim() != 2) {
    MS_LOGE("matrix should has two dim, in fact: A has %d dims, B has %d dims, C has %d dims", A->GetNDim(),
            B->GetNDim(), C->GetNDim());
    return RET_ERROR;
  }

  Vector<int64_t> aShape = A->GetDims();
  Vector<int64_t> bShape = B->GetDims();
  int64_t height = aShape[0];
  int64_t mid = aShape[1];
  int64_t width = bShape[1];
  if (mid != bShape[0]) {
#if defined(__arm__)
    MS_LOGE("A's cols(%lld) should be equals to B's rows(%lld)", mid, bShape[0]);
#else
    MS_LOGE("A's cols(%ld) should be equals to B's rows(%ld)", mid, bShape[0]);
#endif
    return RET_ERROR;
  }

  auto APtr = static_cast<float *>(A->GetData());
  auto BPtr = static_cast<float *>(B->GetData());
  auto CPtr = static_cast<float *>(C->GetData());

  int64_t AStride = mid;
  int64_t BStride = width;
  int64_t CStride = width;

  for (int h = 0; h < height; ++h) {
    auto src1Ptr = APtr + h * AStride;
    auto dstPtr = CPtr + h * CStride;
#ifdef MS_USE_NEON
    int w = 0;
    for (; w <= width - 16; w += 16) {
      auto src2Ptr = BPtr + w;
      float32x4_t sum1 = vdupq_n_f32(0.0);
      float32x4_t sum2 = vdupq_n_f32(0.0);
      float32x4_t sum3 = vdupq_n_f32(0.0);
      float32x4_t sum4 = vdupq_n_f32(0.0);

      for (int i = 0; i < mid; i++) {
        auto tempPtr = src2Ptr + i * BStride;
        float32x4_t tempA = vdupq_n_f32(src1Ptr[i]);
        float32x4_t tempB1 = vld1q_f32(tempPtr);
        float32x4_t tempB2 = vld1q_f32(tempPtr + 4);
        float32x4_t tempB3 = vld1q_f32(tempPtr + 8);
        float32x4_t tempB4 = vld1q_f32(tempPtr + 12);

        sum1 = vmlaq_f32(sum1, tempA, tempB1);
        sum2 = vmlaq_f32(sum2, tempA, tempB2);
        sum3 = vmlaq_f32(sum3, tempA, tempB3);
        sum4 = vmlaq_f32(sum4, tempA, tempB4);
      }

      vst1q_f32(dstPtr + w, sum1);
      vst1q_f32(dstPtr + w + 4, sum2);
      vst1q_f32(dstPtr + w + 8, sum3);
      vst1q_f32(dstPtr + w + 12, sum4);
    }

    for (; w <= width - 4; w += 4) {
      float32x4_t sum = vdupq_n_f32(0.0);
      auto src2Ptr = BPtr + w;
      for (int i = 0; i < mid; i++) {
        auto tmp = src2Ptr + i * BStride;
        float32x4_t a4 = vdupq_n_f32(src1Ptr[i]);
        float32x4_t b4 = vld1q_f32(tmp);
        sum = vmlaq_f32(sum, a4, b4);
      }
      vst1q_f32(dstPtr + w, sum);
    }
#endif
    for (int w = 0; w < width; w++) {
      auto src2Ptr = BPtr + w;
      float res = 0.0f;
      for (int i = 0; i < mid; i++) {
        res += src1Ptr[i] * src2Ptr[i * BStride];
      }
      dstPtr[w] = res;
    }
  }

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore
