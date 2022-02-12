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

#include "nnacl/fp16/common_func_fp16.h"

void PostConvFuncCommFp16(float16_t *out_ptr, const float16_t *src_ptr_, const float16_t *bias_ptr,
                          size_t output_channel, size_t plane_size, size_t oc_stride, size_t hw_stride,
                          ActType act_type, int size) {
  if (size == 0) {
    return;
  }
  for (int oc = 0; oc < output_channel; oc++) {
    int oc_div = oc / size, oc_mod = oc % size;
    for (int hw = 0; hw < plane_size; hw++) {
      int src_index = oc_div * size * hw_stride + hw * size + oc_mod;
      int dst_index = hw * oc_stride + oc;
      float16_t value = src_ptr_[src_index];
      if (bias_ptr != NULL) {
        value = value + bias_ptr[oc];
      }
      value = (act_type == ActType_Relu || act_type == ActType_Relu6) ? (MSMAX(0.f, value)) : (value);
      value = (act_type == ActType_Relu6) ? (MSMIN(6.f, value)) : (value);
      out_ptr[dst_index] = value;
    }
  }
  return;
}

void PostConvFuncFp16C8(const float16_t *c8_out, float16_t *nhwc_out, const float16_t *bias, size_t oc, size_t plane,
                        size_t oc_stride, ActType act_type) {
#ifdef ENABLE_ARM64
  size_t oc8mod = oc % C8NUM;
  size_t oc8div = oc - oc8mod;
  size_t stride_size = oc_stride * sizeof(float16_t);
  PostFuncBiasReluC8Fp16(nhwc_out, c8_out, bias, oc8div, oc8mod, plane, stride_size, act_type);
#else
  PostConvFuncCommFp16(nhwc_out, c8_out, bias, oc, plane, oc_stride, plane, act_type, C8NUM);
#endif
}

void WinogradPostConvFuncFp16C8(const float16_t *c8_out, float16_t *nhwc_out, const float16_t *bias, size_t oc,
                                size_t plane, size_t plane_stride, ActType act_type) {
#ifdef ENABLE_ARM64
  size_t oc8mod = oc % C8NUM;
  size_t oc8div = oc - oc8mod;
  size_t stride_size = (plane_stride - plane) * C8NUM * sizeof(float16_t);
  WinogradPostFuncBiasReluC8Fp16(nhwc_out, c8_out, bias, oc8div, oc8mod, plane, stride_size, act_type);
#else
  PostConvFuncCommFp16(nhwc_out, c8_out, bias, oc, plane, oc, plane_stride, act_type, C8NUM);
#endif
}

static inline void ActBlock1Fp16(float16x8_t *v1, size_t relu, size_t relu6) {
  float16x8_t zero_ma = vdupq_n_f16(0.0f);
  float16x8_t relu6_ma = vdupq_n_f16(6.0f);
  if (relu || relu6) {
    *v1 = vmaxq_f16(zero_ma, *v1);
  }
  if (relu6) {
    *v1 = vminq_f16(relu6_ma, *v1);
  }
}

static inline void ActBlock2Fp16(float16x8_t *v1, float16x8_t *v2, size_t relu, size_t relu6) {
  float16x8_t zero_ma = vdupq_n_f16(0.0f);
  float16x8_t relu6_ma = vdupq_n_f16(6.0f);
  if (relu || relu6) {
    *v1 = vmaxq_f16(zero_ma, *v1);
    *v2 = vmaxq_f16(zero_ma, *v2);
  }
  if (relu6) {
    *v1 = vminq_f16(relu6_ma, *v1);
    *v2 = vminq_f16(relu6_ma, *v2);
  }
}

static inline void ActBlock4Fp16(float16x8_t *v1, float16x8_t *v2, float16x8_t *v3, float16x8_t *v4, size_t relu,
                                 size_t relu6) {
  float16x8_t zero_ma = vdupq_n_f16(0.0f);
  float16x8_t relu6_ma = vdupq_n_f16(6.0f);
  if (relu || relu6) {
    *v1 = vmaxq_f16(zero_ma, *v1);
    *v2 = vmaxq_f16(zero_ma, *v2);
    *v3 = vmaxq_f16(zero_ma, *v3);
    *v4 = vmaxq_f16(zero_ma, *v4);
  }
  if (relu6) {
    *v1 = vminq_f16(relu6_ma, *v1);
    *v2 = vminq_f16(relu6_ma, *v2);
    *v3 = vminq_f16(relu6_ma, *v3);
    *v4 = vminq_f16(relu6_ma, *v4);
  }
}

static inline void ActBlock8Fp16(float16x8_t *v1, float16x8_t *v2, float16x8_t *v3, float16x8_t *v4, float16x8_t *v5,
                                 float16x8_t *v6, float16x8_t *v7, float16x8_t *v8, size_t relu_type) {
  float16x8_t relu6 = vdupq_n_f16(6.0);
  float16x8_t zero = vdupq_n_f16(0.0f);
  switch (relu_type) {
    case 3:
      *v1 = vminq_f16(*v1, relu6);
      *v2 = vminq_f16(*v2, relu6);
      *v3 = vminq_f16(*v3, relu6);
      *v4 = vminq_f16(*v4, relu6);
      *v5 = vminq_f16(*v5, relu6);
      *v6 = vminq_f16(*v6, relu6);
      *v7 = vminq_f16(*v7, relu6);
      *v8 = vminq_f16(*v8, relu6);
    case 1:
      *v1 = vmaxq_f16(*v1, zero);
      *v2 = vmaxq_f16(*v2, zero);
      *v3 = vmaxq_f16(*v3, zero);
      *v4 = vmaxq_f16(*v4, zero);
      *v5 = vmaxq_f16(*v5, zero);
      *v6 = vmaxq_f16(*v6, zero);
      *v7 = vmaxq_f16(*v7, zero);
      *v8 = vmaxq_f16(*v8, zero);
      break;
    default:
      break;
  }
}

static inline void ActBlock12Fp16(float16x8_t *v1, float16x8_t *v2, float16x8_t *v3, float16x8_t *v4, float16x8_t *v5,
                                  float16x8_t *v6, float16x8_t *v7, float16x8_t *v8, float16x8_t *v9, float16x8_t *v10,
                                  float16x8_t *v11, float16x8_t *v12, size_t relu, size_t relu6) {
  if (relu || relu6) {
    float16x8_t zero_ma = vdupq_n_f16(0.0f);
    *v1 = vmaxq_f16(zero_ma, *v1);
    *v2 = vmaxq_f16(zero_ma, *v2);
    *v3 = vmaxq_f16(zero_ma, *v3);
    *v4 = vmaxq_f16(zero_ma, *v4);
    *v5 = vmaxq_f16(zero_ma, *v5);
    *v6 = vmaxq_f16(zero_ma, *v6);
    *v7 = vmaxq_f16(zero_ma, *v7);
    *v8 = vmaxq_f16(zero_ma, *v8);
    *v9 = vmaxq_f16(zero_ma, *v9);
    *v10 = vmaxq_f16(zero_ma, *v10);
    *v11 = vmaxq_f16(zero_ma, *v11);
    *v12 = vmaxq_f16(zero_ma, *v12);
  }
  if (relu6) {
    float16x8_t relu6_ma = vdupq_n_f16(6.0f);
    *v1 = vminq_f16(relu6_ma, *v1);
    *v2 = vminq_f16(relu6_ma, *v2);
    *v3 = vminq_f16(relu6_ma, *v3);
    *v4 = vminq_f16(relu6_ma, *v4);
    *v5 = vminq_f16(relu6_ma, *v5);
    *v6 = vminq_f16(relu6_ma, *v6);
    *v7 = vminq_f16(relu6_ma, *v7);
    *v8 = vminq_f16(relu6_ma, *v8);
    *v9 = vminq_f16(relu6_ma, *v9);
    *v10 = vminq_f16(relu6_ma, *v10);
    *v11 = vminq_f16(relu6_ma, *v11);
    *v12 = vminq_f16(relu6_ma, *v12);
  }
}

void WinogradPostFuncBiasReluC8Fp16(float16_t *dst, const float16_t *src, const float16_t *bias, size_t oc8div,
                                    size_t oc8mod, size_t plane_size, size_t plane_stride, size_t relu_type) {
  size_t stride = oc8div + oc8mod;
  plane_stride /= sizeof(float16_t);
  int loop_c8 = 0;
  size_t src_stride = plane_size * C8NUM + plane_stride;
  for (; loop_c8 <= (int)(oc8div)-C32NUM; loop_c8 += C32NUM) {
    size_t plane_size_tmp = plane_size;
    float16_t *dst_c8 = dst + loop_c8;
    float16x8_t bias1 = vdupq_n_f16(0.0f);
    float16x8_t bias2 = vdupq_n_f16(0.0f);
    float16x8_t bias3 = vdupq_n_f16(0.0f);
    float16x8_t bias4 = vdupq_n_f16(0.0f);
    if (bias != NULL) {
      bias1 = vld1q_f16(bias);
      bias2 = vld1q_f16(bias + C8NUM);
      bias3 = vld1q_f16(bias + C16NUM);
      bias4 = vld1q_f16(bias + C24NUM);
      bias += C32NUM;
    }
    for (; plane_size_tmp >= C4NUM; plane_size_tmp -= C4NUM) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + C8NUM);
      float16x8_t src5 = vld1q_f16(src + src_stride);
      float16x8_t src6 = vld1q_f16(src + src_stride + C8NUM);
      float16x8_t src9 = vld1q_f16(src + src_stride * C2NUM);
      float16x8_t src10 = vld1q_f16(src + src_stride * C2NUM + C8NUM);
      float16x8_t src13 = vld1q_f16(src + src_stride * C3NUM);
      float16x8_t src14 = vld1q_f16(src + src_stride * C3NUM + C8NUM);

      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias1);
      src5 = vaddq_f16(src5, bias2);
      src6 = vaddq_f16(src6, bias2);
      src9 = vaddq_f16(src9, bias3);
      src10 = vaddq_f16(src10, bias3);
      src13 = vaddq_f16(src13, bias4);
      src14 = vaddq_f16(src14, bias4);

      ActBlock8Fp16(&src1, &src2, &src5, &src6, &src9, &src10, &src13, &src14, relu_type);

      vst1q_f16(dst_c8, src1);
      vst1q_f16(dst_c8 + C8NUM, src5);
      vst1q_f16(dst_c8 + C16NUM, src9);
      vst1q_f16(dst_c8 + C24NUM, src13);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src2);
      vst1q_f16(dst_c8 + C8NUM, src6);
      vst1q_f16(dst_c8 + C16NUM, src10);
      vst1q_f16(dst_c8 + C24NUM, src14);
      dst_c8 += stride;

      float16x8_t src3 = vld1q_f16(src + C16NUM);
      float16x8_t src4 = vld1q_f16(src + C24NUM);
      float16x8_t src7 = vld1q_f16(src + src_stride + C16NUM);
      float16x8_t src8 = vld1q_f16(src + src_stride + C24NUM);
      float16x8_t src11 = vld1q_f16(src + src_stride * C2NUM + C16NUM);
      float16x8_t src12 = vld1q_f16(src + src_stride * C2NUM + C24NUM);
      float16x8_t src15 = vld1q_f16(src + src_stride * C3NUM + C16NUM);
      float16x8_t src16 = vld1q_f16(src + src_stride * C3NUM + C24NUM);
      src3 = vaddq_f16(src3, bias1);
      src4 = vaddq_f16(src4, bias1);
      src7 = vaddq_f16(src7, bias2);
      src8 = vaddq_f16(src8, bias2);
      src11 = vaddq_f16(src11, bias3);
      src12 = vaddq_f16(src12, bias3);
      src15 = vaddq_f16(src15, bias4);
      src16 = vaddq_f16(src16, bias4);

      ActBlock8Fp16(&src3, &src4, &src7, &src8, &src11, &src12, &src15, &src16, relu_type);

      vst1q_f16(dst_c8, src3);
      vst1q_f16(dst_c8 + C8NUM, src7);
      vst1q_f16(dst_c8 + C16NUM, src11);
      vst1q_f16(dst_c8 + C24NUM, src15);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src4);
      vst1q_f16(dst_c8 + C8NUM, src8);
      vst1q_f16(dst_c8 + C16NUM, src12);
      vst1q_f16(dst_c8 + C24NUM, src16);
      dst_c8 += stride;
      src += C32NUM;
    }
    for (; plane_size_tmp > 0; plane_size_tmp -= 1) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + src_stride);
      float16x8_t src3 = vld1q_f16(src + src_stride * C2NUM);
      float16x8_t src4 = vld1q_f16(src + src_stride * C3NUM);
      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias2);
      src3 = vaddq_f16(src3, bias3);
      src4 = vaddq_f16(src4, bias4);

      ActBlock4Fp16(&src1, &src2, &src3, &src4, relu_type == 1, relu_type == C3NUM);

      vst1q_f16(dst_c8, src1);
      vst1q_f16(dst_c8 + C8NUM, src2);
      vst1q_f16(dst_c8 + C16NUM, src3);
      vst1q_f16(dst_c8 + C24NUM, src4);
      dst_c8 += stride;
      src += C8NUM;
    }
    src += plane_stride;
    src += C3NUM * src_stride;
  }
  for (; loop_c8 <= (int)(oc8div)-C24NUM; loop_c8 += C24NUM) {
    size_t plane_size_tmp = plane_size;
    float16_t *dst_c8 = dst + loop_c8;
    float16x8_t bias1 = vdupq_n_f16(0.0f);
    float16x8_t bias2 = vdupq_n_f16(0.0f);
    float16x8_t bias3 = vdupq_n_f16(0.0f);
    if (bias != NULL) {
      bias1 = vld1q_f16(bias);
      bias2 = vld1q_f16(bias + C8NUM);
      bias3 = vld1q_f16(bias + C16NUM);
      bias += C24NUM;
    }
    for (; plane_size_tmp >= C4NUM; plane_size_tmp -= C4NUM) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + C8NUM);
      float16x8_t src3 = vld1q_f16(src + C16NUM);
      float16x8_t src4 = vld1q_f16(src + C24NUM);
      float16x8_t src5 = vld1q_f16(src + src_stride);
      float16x8_t src6 = vld1q_f16(src + src_stride + C8NUM);
      float16x8_t src7 = vld1q_f16(src + src_stride + C16NUM);
      float16x8_t src8 = vld1q_f16(src + src_stride + C24NUM);
      float16x8_t src9 = vld1q_f16(src + src_stride * C2NUM);
      float16x8_t src10 = vld1q_f16(src + src_stride * C2NUM + C8NUM);
      float16x8_t src11 = vld1q_f16(src + src_stride * C2NUM + C16NUM);
      float16x8_t src12 = vld1q_f16(src + src_stride * C2NUM + C24NUM);
      src += C32NUM;
      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias1);
      src3 = vaddq_f16(src3, bias1);
      src4 = vaddq_f16(src4, bias1);
      src5 = vaddq_f16(src5, bias2);
      src6 = vaddq_f16(src6, bias2);
      src7 = vaddq_f16(src7, bias2);
      src8 = vaddq_f16(src8, bias2);
      src9 = vaddq_f16(src9, bias3);
      src10 = vaddq_f16(src10, bias3);
      src11 = vaddq_f16(src11, bias3);
      src12 = vaddq_f16(src12, bias3);

      ActBlock12Fp16(&src1, &src2, &src3, &src4, &src5, &src6, &src7, &src8, &src9, &src10, &src11, &src12,
                     relu_type == 1, relu_type == C3NUM);

      vst1q_f16(dst_c8, src1);
      vst1q_f16(dst_c8 + C8NUM, src5);
      vst1q_f16(dst_c8 + C16NUM, src9);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src2);
      vst1q_f16(dst_c8 + C8NUM, src6);
      vst1q_f16(dst_c8 + C16NUM, src10);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src3);
      vst1q_f16(dst_c8 + C8NUM, src7);
      vst1q_f16(dst_c8 + C16NUM, src11);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src4);
      vst1q_f16(dst_c8 + C8NUM, src8);
      vst1q_f16(dst_c8 + C16NUM, src12);
      dst_c8 += stride;
    }
    for (; plane_size_tmp > 0; plane_size_tmp -= 1) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + src_stride);
      float16x8_t src3 = vld1q_f16(src + src_stride * C2NUM);
      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias2);
      src3 = vaddq_f16(src3, bias3);

      ActBlock1Fp16(&src1, relu_type == 1, relu_type == C3NUM);
      ActBlock1Fp16(&src2, relu_type == 1, relu_type == C3NUM);
      ActBlock1Fp16(&src3, relu_type == 1, relu_type == C3NUM);

      vst1q_f16(dst_c8, src1);
      vst1q_f16(dst_c8 + C8NUM, src2);
      vst1q_f16(dst_c8 + C16NUM, src3);
      dst_c8 += stride;
      src += C8NUM;
    }
    src += plane_stride;
    src += C2NUM * src_stride;
  }
  for (; loop_c8 <= (int)(oc8div)-C16NUM; loop_c8 += C16NUM) {
    size_t plane_size_tmp = plane_size;
    float16_t *dst_c8 = dst + loop_c8;
    float16x8_t bias1 = vdupq_n_f16(0.0f);
    float16x8_t bias2 = vdupq_n_f16(0.0f);
    if (bias != NULL) {
      bias1 = vld1q_f16(bias);
      bias2 = vld1q_f16(bias + C8NUM);
      bias += C16NUM;
    }
    for (; plane_size_tmp >= C4NUM; plane_size_tmp -= C4NUM) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + C8NUM);
      float16x8_t src3 = vld1q_f16(src + C16NUM);
      float16x8_t src4 = vld1q_f16(src + C24NUM);
      float16x8_t src5 = vld1q_f16(src + src_stride);
      float16x8_t src6 = vld1q_f16(src + src_stride + C8NUM);
      float16x8_t src7 = vld1q_f16(src + src_stride + C16NUM);
      float16x8_t src8 = vld1q_f16(src + src_stride + C24NUM);
      src += C32NUM;
      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias1);
      src3 = vaddq_f16(src3, bias1);
      src4 = vaddq_f16(src4, bias1);
      src5 = vaddq_f16(src5, bias2);
      src6 = vaddq_f16(src6, bias2);
      src7 = vaddq_f16(src7, bias2);
      src8 = vaddq_f16(src8, bias2);

      ActBlock8Fp16(&src1, &src2, &src3, &src4, &src5, &src6, &src7, &src8, relu_type);

      vst1q_f16(dst_c8, src1);
      vst1q_f16(dst_c8 + C8NUM, src5);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src2);
      vst1q_f16(dst_c8 + C8NUM, src6);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src3);
      vst1q_f16(dst_c8 + C8NUM, src7);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src4);
      vst1q_f16(dst_c8 + C8NUM, src8);
      dst_c8 += stride;
    }
    for (; plane_size_tmp > 0; plane_size_tmp -= 1) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + src_stride);
      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias2);

      ActBlock2Fp16(&src1, &src2, relu_type == 1, relu_type == C3NUM);

      vst1q_f16(dst_c8, src1);
      vst1q_f16(dst_c8 + C8NUM, src2);
      dst_c8 += stride;
      src += C8NUM;
    }
    src += plane_stride;
    src += src_stride;
  }
  for (; loop_c8 < (int)(oc8div); loop_c8 += C8NUM) {
    size_t plane_size_tmp = plane_size;
    float16_t *dst_c8 = dst + loop_c8;
    float16x8_t bias1 = vdupq_n_f16(0.0f);
    if (bias != NULL) {
      bias1 = vld1q_f16(bias);
      bias += C8NUM;
    }
    for (; plane_size_tmp >= C4NUM; plane_size_tmp -= C4NUM) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + C8NUM);
      float16x8_t src3 = vld1q_f16(src + C16NUM);
      float16x8_t src4 = vld1q_f16(src + C24NUM);
      src += C32NUM;
      src1 = vaddq_f16(src1, bias1);
      src2 = vaddq_f16(src2, bias1);
      src3 = vaddq_f16(src3, bias1);
      src4 = vaddq_f16(src4, bias1);

      ActBlock4Fp16(&src1, &src2, &src3, &src4, relu_type == 1, relu_type == C3NUM);

      vst1q_f16(dst_c8, src1);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src2);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src3);
      dst_c8 += stride;
      vst1q_f16(dst_c8, src4);
      dst_c8 += stride;
    }
    for (; plane_size_tmp > 0; plane_size_tmp -= 1) {
      float16x8_t src1 = vld1q_f16(src);
      src1 = vaddq_f16(src1, bias1);

      ActBlock1Fp16(&src1, relu_type == 1, relu_type == C3NUM);

      vst1q_f16(dst_c8, src1);
      dst_c8 += stride;
      src += C8NUM;
    }
    src += plane_stride;
  }
  if (oc8mod == 0) {
    return;
  }
  float16x8_t bias1 = vdupq_n_f16(0.0f);
  if (bias != NULL) {
    bias1 = vld1q_f16(bias);
    bias += C8NUM;
  }
  float16_t *dst_c1 = dst + oc8div;
  for (size_t plane_size_tmp = plane_size; plane_size_tmp > 0; plane_size_tmp -= 1, src += C8NUM, dst_c1 += stride) {
    float16x8_t src1 = vld1q_f16(src);
    src1 = vaddq_f16(src1, bias1);

    ActBlock1Fp16(&src1, relu_type == 1, relu_type == C3NUM);

    switch (oc8mod) {
      case 1:
        dst_c1[0] = src1[0];
        break;
      case C2NUM:
        dst_c1[0] = src1[0];
        dst_c1[1] = src1[1];
        break;
      case C3NUM:
        dst_c1[0] = src1[0];
        dst_c1[1] = src1[1];
        dst_c1[C2NUM] = src1[C2NUM];
        break;
      case C4NUM:
        dst_c1[0] = src1[0];
        dst_c1[1] = src1[1];
        dst_c1[C2NUM] = src1[C2NUM];
        dst_c1[C3NUM] = src1[C3NUM];
        break;
      case C5NUM:
        dst_c1[0] = src1[0];
        dst_c1[1] = src1[1];
        dst_c1[C2NUM] = src1[C2NUM];
        dst_c1[C3NUM] = src1[C3NUM];
        dst_c1[C4NUM] = src1[C4NUM];
        break;
      case C6NUM:
        dst_c1[0] = src1[0];
        dst_c1[1] = src1[1];
        dst_c1[C2NUM] = src1[C2NUM];
        dst_c1[C3NUM] = src1[C3NUM];
        dst_c1[C4NUM] = src1[C4NUM];
        dst_c1[C5NUM] = src1[C5NUM];
        break;
      case C7NUM:
        dst_c1[0] = src1[0];
        dst_c1[1] = src1[1];
        dst_c1[C2NUM] = src1[C2NUM];
        dst_c1[C3NUM] = src1[C3NUM];
        dst_c1[C4NUM] = src1[C4NUM];
        dst_c1[C5NUM] = src1[C5NUM];
        dst_c1[C6NUM] = src1[C6NUM];
        break;
      default:
        break;
    }
  }
}
