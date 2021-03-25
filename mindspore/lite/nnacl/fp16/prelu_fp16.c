/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
// * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "nnacl/fp16/prelu_fp16.h"

void PRelu(const float16_t *input, float16_t *output, float16_t *slope, int start, int end, int channel) {
  for (int i = start; i < end; i++) {
    const float16_t *cur_in = input + i * channel;
    float16_t *cur_out = output + i * channel;
    int j = 0;
#ifdef ENABLE_ARM64
    for (; j < channel - 7; j += 8) {
      float16x8_t in = vld1q_f16(cur_in + j);
      float16x8_t s = vld1q_f16(slope + j);
      float16x8_t mul = vmulq_f16(in, s);
      float16x8_t zero = vmovq_n_f16(0.0f);
      float16x8_t res = vbslq_f16(vcgtq_f16(in, zero), in, mul);
      vst1q_f16(cur_out + j, res);
    }
#endif
    for (; j < channel; j++) {
      if (cur_in[j] > 0) {
        cur_out[j] = cur_in[j];
      } else {
        cur_out[j] = cur_in[j] * slope[j];
      }
    }
  }
}

void PReluShareChannel(const float16_t *input, float16_t *output, float16_t slope, int start, int end) {
  for (int i = start; i < end; i++) {
    if (input[i] > 0) {
      output[i] = input[i];
    } else {
      output[i] = input[i] * slope;
    }
  }
}
