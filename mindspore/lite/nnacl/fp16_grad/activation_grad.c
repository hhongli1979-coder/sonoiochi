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

#include <math.h>
#include "nnacl/op_base.h"
#include "nnacl/fp16/arithmetic_fp16.h"
#include "nnacl/fp16_grad/activation_grad.h"
#include "nnacl/errorcode.h"

inline int ReluGrad(float *src0, float *src1, size_t length, float *dst) {
    int i = 0;
#ifdef ENABLE_NEON
  float16x8_t zero_4 = vdupq_n_f16(0);
  for (; i < length - 4; i += 4) {
    float16x8_t src1_4 = vld1q_f16(src1 + i);
    float16x8_t src0_4 = vld1q_f16(src0 + i);
    uint16x8_t mask_4 = vcgtq_f16(src1_4, zero_4);
    float16x8_t dst_4 = vbslq_f16(mask_4, src0_4, zero_4);
    vst1q_f16(dst + i, dst_4);
  }
#endif
    for (; i < length; ++i) {
        dst[i] = (src1[i] > 0.0f) ? src0[i] : 0.0f;
    }
    return NNACL_OK;
}

int SigmoidGrad(float *src0, float *src1, size_t length, float *dst) {
    for (size_t i = 0; i < length; ++i) {
        dst[i] = src0[i] * (src1[i] * (1.0f - src1[i]));
    }
    return NNACL_OK;
}

int LogGrad(float *src0, float *src1, size_t length, float *dst) {
    for (size_t i = 0; i < length; ++i) {
        dst[i] = src0[i] * 1.0f / (src1[i] * log(10));
    }
    return NNACL_OK;
}