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

#include "nnacl/fp16/deconv_winograd_fp16.h"
#include "nnacl/base/minimal_filtering_generator.h"

void DeConvWgInputPackFp16(const float16_t *src_ptr, float16_t *dst_ptr, int channel, int stride) {
  int ic8div = channel / C8NUM;
  int ic8mod = channel % C8NUM;
  const float16_t *src = src_ptr;
  float16_t *dst = dst_ptr;

  for (int ic = 0; ic < ic8div; ic++) {
    vst1q_f16(dst, vld1q_f16(src));
    dst += stride;
    src += C8NUM;
  }

  if (ic8mod != 0) {
    int ic_res = 0;
    for (; ic_res < ic8mod; ic_res++) {
      dst[ic_res] = src[ic_res];
    }
    for (; ic_res < C8NUM; ic_res++) {
      dst[ic_res] = 0;
    }
  }
  return;
}

#ifdef ENABLE_ARM82_A32
void DeconvWgMergeFp16A32Fun(const float16_t *src_ptr, float16_t *dst_ptr, size_t src_step, size_t dst_step) {
  asm volatile(
    "mov r0, %[src_ptr]\n"
    "mov r1, %[dst_ptr]\n"
    "mov r2, r1\n"

    "vld1.16 {q0}, [r0], %[src_step]\n"
    "vld1.16 {q2}, [r1], %[dst_step]\n"
    "vld1.16 {q4}, [r0], %[src_step]\n"
    "vld1.16 {q6}, [r1], %[dst_step]\n"
    "vadd.f16 q0, q0, q2\n"
    "vld1.16 {q8}, [r0], %[src_step]\n"
    "vadd.f16 q4, q4, q6\n"
    "vst1.16 {q0}, [r2], %[dst_step]\n"
    "vst1.16 {q4}, [r2], %[dst_step]\n"

    "vld1.16 {q10}, [r1], %[dst_step]\n"
    "vld1.16 {q12}, [r0], %[src_step]\n"
    "vadd.f16 q8, q8, q10\n"
    "vld1.16 {q14}, [r1], %[dst_step]\n"
    "vadd.f16 q12, q12, q14\n"
    "vld1.16 {q0}, [r0], %[src_step]\n"
    "vst1.16 {q8}, [r2], %[dst_step]\n"
    "vst1.16 {q12}, [r2], %[dst_step]\n"

    "vld1.16 {q2}, [r1], %[dst_step]\n"
    "vld1.16 {q4}, [r0], %[src_step]\n"
    "vld1.16 {q6}, [r1], %[dst_step]\n"
    "vadd.f16 q0, q0, q2\n"
    "vadd.f16 q4, q4, q6\n"
    "vst1.16 {q0}, [r2], %[dst_step]\n"
    "vst1.16 {q4}, [r2], %[dst_step]\n"

    "vld1.16 {q8}, [r0], %[src_step]\n"
    "vld1.16 {q10}, [r1], %[dst_step]\n"
    "vld1.16 {q12}, [r0], %[src_step]\n"
    "vld1.16 {q14}, [r1], %[dst_step]\n"
    "vadd.f16 q8, q8, q10\n"
    "vadd.f16 q12, q12, q14\n"
    "vst1.16 {q8}, [r2], %[dst_step]\n"
    "vst1.16 {q12}, [r2], %[dst_step]\n"

    :
    : [ src_ptr ] "r"(src_ptr), [ dst_ptr ] "r"(dst_ptr), [ src_step ] "r"(src_step), [ dst_step ] "r"(dst_step)
    : "r0", "r1", "r2", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7");
}
#endif

void DeConvWgMergeFp16(const float16_t *src, float16_t *dst, size_t src_stride, size_t dst_stride, size_t count) {
  const float16_t *src_ptr = src;
  float16_t *dst_ptr = dst;
  size_t cuont8 = count / C8NUM * C8NUM;
  int i = 0;
  for (; i < cuont8; i += C8NUM) {
#ifdef ENABLE_ARM64
    size_t src_step = src_stride * sizeof(float16_t);
    size_t dst_step = dst_stride * sizeof(float16_t);
    asm volatile(
      "mov x7, %[src_ptr]\n"
      "mov x8, %[dst_ptr]\n"
      "mov x10, x8\n"

      "ld1 {v0.8h}, [x7], %[src_step]\n"
      "ld1 {v1.8h}, [x8], %[dst_step]\n"
      "ld1 {v2.8h}, [x7], %[src_step]\n"
      "ld1 {v3.8h}, [x8], %[dst_step]\n"
      "fadd v0.8h, v0.8h, v1.8h\n"
      "ld1 {v4.8h}, [x7], %[src_step]\n"
      "fadd v2.8h, v2.8h, v3.8h\n"
      "st1 {v0.8h}, [x10], %[dst_step]\n"
      "st1 {v2.8h}, [x10], %[dst_step]\n"

      "ld1 {v5.8h}, [x8], %[dst_step]\n"
      "ld1 {v6.8h}, [x7], %[src_step]\n"
      "fadd v4.8h, v4.8h, v5.8h\n"
      "ld1 {v7.8h}, [x8], %[dst_step]\n"
      "fadd v6.8h, v6.8h, v7.8h\n"
      "ld1 {v0.8h}, [x7], %[src_step]\n"
      "st1 {v4.8h}, [x10], %[dst_step]\n"
      "st1 {v6.8h}, [x10], %[dst_step]\n"

      "ld1 {v1.8h}, [x8], %[dst_step]\n"
      "ld1 {v2.8h}, [x7], %[src_step]\n"
      "ld1 {v3.8h}, [x8], %[dst_step]\n"
      "fadd v0.8h, v0.8h, v1.8h\n"
      "fadd v2.8h, v2.8h, v3.8h\n"
      "st1 {v0.8h}, [x10], %[dst_step]\n"
      "st1 {v2.8h}, [x10], %[dst_step]\n"

      "ld1 {v4.8h}, [x7], %[src_step]\n"
      "ld1 {v5.8h}, [x8], %[dst_step]\n"
      "ld1 {v6.8h}, [x7], %[src_step]\n"
      "ld1 {v7.8h}, [x8], %[dst_step]\n"
      "fadd v4.8h, v4.8h, v5.8h\n"
      "fadd v6.8h, v6.8h, v7.8h\n"
      "st1 {v4.8h}, [x10], %[dst_step]\n"
      "st1 {v6.8h}, [x10], %[dst_step]\n"

      :
      : [ src_ptr ] "r"(src_ptr), [ dst_ptr ] "r"(dst_ptr), [ src_step ] "r"(src_step), [ dst_step ] "r"(dst_step)
      : "x7", "x8", "x10", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
#elif defined(ENABLE_ARM82_A32)
    size_t src_step = src_stride * sizeof(float16_t);
    size_t dst_step = dst_stride * sizeof(float16_t);
    DeconvWgMergeFp16A32Fun(src_ptr, dst_ptr, src_step, dst_step);
#else
    for (int j = 0; j < C8NUM; j++) {
      const float16_t *s = src_ptr + j * src_stride;
      float16_t *d = dst_ptr + j * dst_stride;
      for (int k = 0; k < C8NUM; k++) {
        d[k] += s[k];
      }
    }
#endif
    src_ptr += C8NUM * src_stride;
    dst_ptr += C8NUM * dst_stride;
  }

  for (; i < count; i++) {
    float16x8_t src_data = vld1q_f16(src_ptr);
    float16x8_t dst_data = vld1q_f16(dst_ptr);
    dst_data = vaddq_f16(src_data, dst_data);
    vst1q_f16(dst_ptr, dst_data);

    src_ptr += src_stride;
    dst_ptr += dst_stride;
  }
  return;
}

void DeConvWgMergeFp16_tmp(const float16_t *src, float16_t *dst, size_t src_stride, size_t dst_stride, size_t count) {
  const float16_t *src_ptr = src;
  float16_t *dst_ptr = dst;
  size_t count8 = count / C8NUM * C8NUM;
  size_t count4 = count / C4NUM * C4NUM;
  int i = 0;
  for (; i < count8; i += C8NUM) {
    float16x8_t src1 = vld1q_f16(src_ptr + 0 * src_stride);
    float16x8_t src2 = vld1q_f16(src_ptr + 1 * src_stride);
    float16x8_t src3 = vld1q_f16(src_ptr + 2 * src_stride);
    float16x8_t src4 = vld1q_f16(src_ptr + 3 * src_stride);
    float16x8_t src5 = vld1q_f16(src_ptr + 4 * src_stride);
    float16x8_t src6 = vld1q_f16(src_ptr + 5 * src_stride);
    float16x8_t src7 = vld1q_f16(src_ptr + 6 * src_stride);
    float16x8_t src8 = vld1q_f16(src_ptr + 7 * src_stride);
    float16x8_t dst1 = vld1q_f16(dst_ptr + 0 * dst_stride);
    float16x8_t dst2 = vld1q_f16(dst_ptr + 1 * dst_stride);
    float16x8_t dst3 = vld1q_f16(dst_ptr + 2 * dst_stride);
    float16x8_t dst4 = vld1q_f16(dst_ptr + 3 * dst_stride);
    float16x8_t dst5 = vld1q_f16(dst_ptr + 4 * dst_stride);
    float16x8_t dst6 = vld1q_f16(dst_ptr + 5 * dst_stride);
    float16x8_t dst7 = vld1q_f16(dst_ptr + 6 * dst_stride);
    float16x8_t dst8 = vld1q_f16(dst_ptr + 7 * dst_stride);
    dst1 = vaddq_f16(dst1, src1);
    dst2 = vaddq_f16(dst2, src2);
    dst3 = vaddq_f16(dst3, src3);
    dst4 = vaddq_f16(dst4, src4);
    dst5 = vaddq_f16(dst5, src5);
    dst6 = vaddq_f16(dst6, src6);
    dst7 = vaddq_f16(dst7, src7);
    dst8 = vaddq_f16(dst8, src8);
    vst1q_f16(dst_ptr + 0 * dst_stride, dst1);
    vst1q_f16(dst_ptr + 1 * dst_stride, dst2);
    vst1q_f16(dst_ptr + 2 * dst_stride, dst3);
    vst1q_f16(dst_ptr + 3 * dst_stride, dst4);
    vst1q_f16(dst_ptr + 4 * dst_stride, dst5);
    vst1q_f16(dst_ptr + 5 * dst_stride, dst6);
    vst1q_f16(dst_ptr + 6 * dst_stride, dst7);
    vst1q_f16(dst_ptr + 7 * dst_stride, dst8);
    src_ptr += C8NUM * src_stride;
    dst_ptr += C8NUM * dst_stride;
  }
  for (; i < count4; i += C4NUM) {
    float16x8_t src1 = vld1q_f16(src_ptr + 0 * src_stride);
    float16x8_t src2 = vld1q_f16(src_ptr + 1 * src_stride);
    float16x8_t src3 = vld1q_f16(src_ptr + 2 * src_stride);
    float16x8_t src4 = vld1q_f16(src_ptr + 3 * src_stride);
    float16x8_t dst1 = vld1q_f16(dst_ptr + 0 * dst_stride);
    float16x8_t dst2 = vld1q_f16(dst_ptr + 1 * dst_stride);
    float16x8_t dst3 = vld1q_f16(dst_ptr + 2 * dst_stride);
    float16x8_t dst4 = vld1q_f16(dst_ptr + 3 * dst_stride);
    dst1 = vaddq_f16(dst1, src1);
    dst2 = vaddq_f16(dst2, src2);
    dst3 = vaddq_f16(dst3, src3);
    dst4 = vaddq_f16(dst4, src4);
    vst1q_f16(dst_ptr + 0 * dst_stride, dst1);
    vst1q_f16(dst_ptr + 1 * dst_stride, dst2);
    vst1q_f16(dst_ptr + 2 * dst_stride, dst3);
    vst1q_f16(dst_ptr + 3 * dst_stride, dst4);
    src_ptr += C4NUM * src_stride;
    dst_ptr += C4NUM * dst_stride;
  }
  for (; i < count; i++) {
    float16x8_t src_data = vld1q_f16(src_ptr);
    float16x8_t dst_data = vld1q_f16(dst_ptr);
    dst_data = vaddq_f16(src_data, dst_data);
    vst1q_f16(dst_ptr, dst_data);
    src_ptr += src_stride;
    dst_ptr += dst_stride;
  }
}

void DeConvWgCalWgFp16(const float16_t *tile_in, float16_t *tile_out, const float16_t *weight_buf, float16_t *tmp_buf,
                       const float16_t *at_buf, float16_t *a_mid_buf, float16_t *trans_a_buf, bool *transferred,
                       const float16_t *bt_buf, float16_t *b_tmp_buf, int unit_size, int w_start, int h_start,
                       const ConvParameter *conv_param, const DeConvParam *deconv_param) {
  int winograd_plane = unit_size * unit_size;
  if (!transferred[unit_size]) {
    WinogradTransLeftFp16(tile_in, at_buf, a_mid_buf, DECONV_WINOGRAD_DEFAULT_UNIT, unit_size,
                          DECONV_WINOGRAD_DEFAULT_UNIT, deconv_param->ic_div_ * DECONV_WINOGRAD_DEFAULT_TILE);
    WinogradTransRightFp16(a_mid_buf, at_buf, trans_a_buf, unit_size, unit_size, DECONV_WINOGRAD_DEFAULT_UNIT,
                           deconv_param->ic_div_ * DECONV_WINOGRAD_DEFAULT_TILE);
    transferred[unit_size] = true;
  }

  for (int index = 0; index < winograd_plane; index++) {
    float16_t *src = trans_a_buf + index * DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->ic_up_;
    float16_t *dst = tmp_buf + index * deconv_param->oc_up_ * DECONV_WINOGRAD_DEFAULT_TILE;
    const float16_t *weight = weight_buf + index * deconv_param->ic_up_ * deconv_param->oc_up_;
    TiledC8MatmulFp16(dst, src, weight, DECONV_WINOGRAD_DEFAULT_TILE * C8NUM, deconv_param->ic_div_,
                      deconv_param->oc_div_);
  }

  WinogradTransLeftFp16(tmp_buf, bt_buf, b_tmp_buf, unit_size, unit_size, unit_size,
                        deconv_param->oc_div_ * DECONV_WINOGRAD_DEFAULT_TILE);
  WinogradTransRightFp16(b_tmp_buf, bt_buf, tmp_buf, unit_size, unit_size, unit_size,
                         deconv_param->oc_div_ * DECONV_WINOGRAD_DEFAULT_TILE);

  // Add to dest
  for (int uhi = 0; uhi < unit_size; uhi++) {
    int h_index = uhi * conv_param->stride_h_ + h_start;
    for (int uwi = 0; uwi < unit_size; uwi++) {
      int w_index = uwi * conv_param->stride_w_ + w_start;

      float16_t *dst = tile_out + w_index * DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_up_ +
                       h_index * deconv_param->out_tile_w_ * DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_up_;
      float16_t *src = tmp_buf + (uwi + uhi * unit_size) * DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_up_;
      DeConvWgMergeFp16(src, dst, C8NUM, C8NUM, DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_div_);
    }
  }
}

void DeConvWgCalCommFp16(const float16_t *tile_in, float16_t *tile_out, const float16_t *weight, float16_t *tmp_buf,
                         int h_start, int w_start, int h_size, int w_size, const ConvParameter *conv_param,
                         const DeConvParam *deconv_param) {
  int count = deconv_param->oc_div_ * w_size * h_size;
  int in_stride = DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->ic_up_;
  int out_stride = DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_up_;

  for (int hi = 0; hi < DECONV_WINOGRAD_DEFAULT_UNIT; hi++) {
    for (int wi = 0; wi < DECONV_WINOGRAD_DEFAULT_UNIT; wi++) {
      const float16_t *src_in = tile_in + (wi + hi * DECONV_WINOGRAD_DEFAULT_UNIT) * in_stride;
      TiledC8MatmulFp16(tmp_buf, src_in, weight, DECONV_WINOGRAD_DEFAULT_TILE * C8NUM, deconv_param->ic_div_, count);

      for (int uhi = 0; uhi < h_size; uhi++) {
        for (int uwi = 0; uwi < w_size; uwi++) {
          int w_index = (wi + uwi) * conv_param->stride_w_ + w_start;
          int h_index = (hi + uhi) * conv_param->stride_h_ + h_start;
          float16_t *dst = tile_out + h_index * out_stride * deconv_param->out_tile_w_ + w_index * out_stride;
          float16_t *src = tmp_buf + (uwi + uhi * w_size) * out_stride;
          DeConvWgMergeFp16(src, dst, C8NUM, C8NUM, DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_div_);
        }
      }
    }
  }
}

int PackDeConvWgDataFp16(const float16_t *nhwc_weight, DeConvComputeUnit *unit, const ConvParameter *conv_param,
                         const DeConvParam *deconv_param) {
  int tmp_kernel_plane = unit->w_size_ * unit->h_size_;
  int output_channel = conv_param->output_channel_;
  int size = conv_param->input_channel_ * output_channel * tmp_kernel_plane;
  float16_t *current_unit_weight = (float16_t *)malloc(size * sizeof(float16_t));
  if (current_unit_weight == NULL) {
    return NNACL_NULL_PTR;
  }
  for (int ic = 0; ic < conv_param->input_channel_; ic++) {
    const float16_t *src_ic = nhwc_weight + deconv_param->kernel_plane_ * output_channel * ic;
    float16_t *dst_ic = current_unit_weight + tmp_kernel_plane * output_channel * ic;
    for (int uhi = 0; uhi < unit->h_size_; uhi++) {
      for (int uwi = 0; uwi < unit->w_size_; uwi++) {
        int src_h_offset = unit->h_start_ + uhi * conv_param->stride_h_;
        int src_w_offset = unit->w_start_ + uwi * conv_param->stride_w_;
        const float16_t *src_hw = src_ic + (src_h_offset * conv_param->kernel_w_ + src_w_offset) * output_channel;
        float16_t *dst_hw = dst_ic + (uhi * unit->w_size_ + uwi) * output_channel;
        memcpy(dst_hw, src_hw, output_channel * sizeof(float16_t));
      }
    }
  }

  if (unit->use_winograd_) {
    /* Generate winograd  */
    float matrix_g[64];
    float matrix_gt[64];
    float matrix_a[64];
    float matrix_at[64];
    float matrix_b[64];
    float matrix_bt[64];
    int ret = CookToomFilter(matrix_a, matrix_at, matrix_b, matrix_bt, matrix_g, matrix_gt, 0.5f,
                             DECONV_WINOGRAD_DEFAULT_UNIT, unit->h_size_);
    if (ret != NNACL_OK) {
      free(current_unit_weight);
      current_unit_weight = NULL;
      return NNACL_ERRCODE_WINOGRAD_GENERATOR_ERROR;
    }

    /* winograd AT */
    unit->winograd_.AT_ = malloc(unit->winograd_.i_ * unit->winograd_.o_ * sizeof(float16_t));
    if (unit->winograd_.AT_ == NULL) {
      free(current_unit_weight);
      current_unit_weight = NULL;
      return NNACL_NULL_PTR;
    }
    Float32ToFloat16(matrix_at, unit->winograd_.AT_, unit->winograd_.i_ * unit->winograd_.o_);

    /* winograd BT */
    unit->winograd_.BT_ = malloc(unit->winograd_.o_ * unit->winograd_.o_ * sizeof(float16_t));
    if (unit->winograd_.BT_ == NULL) {
      free(current_unit_weight);
      free(unit->winograd_.AT_);
      current_unit_weight = NULL;
      unit->winograd_.AT_ = NULL;
      return NNACL_NULL_PTR;
    }
    Float32ToFloat16(matrix_bt, unit->winograd_.BT_, unit->winograd_.o_ * unit->winograd_.o_);

    /* winograd Weight */
    size = conv_param->input_channel_ * output_channel * unit->winograd_.kh_ * unit->winograd_.kw_;
    float16_t *winograd_unit_weight = (float16_t *)malloc(size * sizeof(float16_t));
    if (winograd_unit_weight == NULL) {
      free(current_unit_weight);
      free(unit->winograd_.AT_);
      free(unit->winograd_.BT_);
      current_unit_weight = NULL;
      unit->winograd_.AT_ = NULL;
      unit->winograd_.BT_ = NULL;
      return NNACL_NULL_PTR;
    }

    WinogradWeightTransformFp16(current_unit_weight, winograd_unit_weight, matrix_g, matrix_gt, C8NUM,
                                unit->winograd_.kh_, unit->h_size_, output_channel, conv_param->input_channel_, false);

    /* reset weight data & info */
    tmp_kernel_plane = unit->winograd_.kh_ * unit->winograd_.kw_;
    free(current_unit_weight);
    current_unit_weight = winograd_unit_weight;
    winograd_unit_weight = NULL;
  }

  /* trans mhwc -> hw1:k1-knc0-c4:k1-knc5-c8:hw2:k1-knc0-c4:k1 */
  float16_t *dst_weight = (float16_t *)unit->weight_;
  size = deconv_param->ic_up_ * deconv_param->oc_up_ * tmp_kernel_plane;
  memset(dst_weight, 0, size * sizeof(float16_t));
  for (int ic = 0; ic < conv_param->input_channel_; ic++) {
    for (int oc = 0; oc < output_channel; oc++) {
      int oc8div = oc / C8NUM, oc8mod = oc % C8NUM;
      for (int upi = 0; upi < tmp_kernel_plane; upi++) {
        int src_index = ic * output_channel * tmp_kernel_plane + upi * output_channel + oc;
        int dst_index = upi * deconv_param->oc_up_ * deconv_param->ic_up_ + oc8div * C8NUM * deconv_param->ic_up_ +
                        ic * C8NUM + oc8mod;
        dst_weight[dst_index] = current_unit_weight[src_index];
      }
    }
  }

  free(current_unit_weight);
  current_unit_weight = NULL;
  return NNACL_OK;
}

void DeconvWgFp16(const float16_t *nhwc_input_, float16_t *tile_in, float16_t *tile_out, int start_index,
                  int calculate_count, const ConvParameter *conv_param, DeConvParam *deconv_param, int task_id) {
  NNACL_CHECK_ZERO_RETURN(deconv_param->in_tile_w_count_);
  /* pack tile input */
  int tile_in_unit_stride = deconv_param->ic_up_ * DECONV_WINOGRAD_DEFAULT_TILE;
  float16x8_t zero = vdupq_n_f16(0.0f);

  for (int unit_index = 0; unit_index < calculate_count; unit_index++) {
    int plane_index = start_index + unit_index;
    int w_unit_index = plane_index % deconv_param->in_tile_w_count_;
    int h_unit_index = plane_index / deconv_param->in_tile_w_count_;
    int w_start = w_unit_index * DECONV_WINOGRAD_DEFAULT_UNIT;
    int h_start = h_unit_index * DECONV_WINOGRAD_DEFAULT_UNIT;

    float16_t *dst_unit = tile_in + unit_index * C8NUM;
    for (int hi = 0; hi < DECONV_WINOGRAD_DEFAULT_UNIT; hi++) {
      for (int wi = 0; wi < DECONV_WINOGRAD_DEFAULT_UNIT; wi++) {
        float16_t *dst = dst_unit + (wi + hi * DECONV_WINOGRAD_DEFAULT_UNIT) * tile_in_unit_stride;
        int w_index = w_start + wi;
        int h_index = h_start + hi;
        if (w_index >= conv_param->input_w_ || h_index >= conv_param->input_h_) {
          for (int ic8_index = 0; ic8_index < deconv_param->ic_div_; ic8_index++) {
            vst1q_f16(dst + ic8_index * DECONV_WINOGRAD_DEFAULT_TILE * C8NUM, zero);
          }
          continue;
        }

        const float16_t *src = nhwc_input_ + (w_index + h_index * conv_param->input_w_) * conv_param->input_channel_;
        DeConvWgInputPackFp16(src, dst, conv_param->input_channel_, DECONV_WINOGRAD_DEFAULT_TILE * C8NUM);
      }
    }
  }

  /* compute */
  bool transferred[DECONV_WINOGRAD_BUFFER_COUNT] = {false};
  for (int i = 0; i < deconv_param->compute_size_; i++) {
    DeConvComputeUnit *unit = &deconv_param->compute_units_[i];
    if (unit->use_winograd_) {
      float16_t *tmp_buf = (float16_t *)unit->tmp_buffer_ + task_id * unit->winograd_.kh_ * unit->winograd_.kw_ *
                                                              deconv_param->oc_up_ * DECONV_WINOGRAD_DEFAULT_TILE;

      /* winograd a buffer */
      if (unit->winograd_.kh_ >= DECONV_WINOGRAD_BUFFER_COUNT) {
        return;
      }
      DeConvWgABuffer *tmp_a = &deconv_param->a_buffer_[unit->winograd_.kh_];
      float16_t *mid_a = (float16_t *)tmp_a->middle_buffer_ + task_id * unit->winograd_.kw_ * unit->winograd_.kh_ *
                                                                DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->ic_up_;
      float16_t *dst_a = (float16_t *)tmp_a->dest_buffer_ + task_id * unit->winograd_.kw_ * unit->winograd_.kh_ *
                                                              DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->ic_up_;
      float16_t *tmp_b = (float16_t *)unit->winograd_.b_buffer_ + task_id * unit->winograd_.kh_ * unit->winograd_.kw_ *
                                                                    DECONV_WINOGRAD_DEFAULT_TILE * deconv_param->oc_up_;
      DeConvWgCalWgFp16(tile_in, tile_out, (float16_t *)unit->weight_, tmp_buf, unit->winograd_.AT_, mid_a, dst_a,
                        transferred, unit->winograd_.BT_, tmp_b, unit->winograd_.kh_, unit->w_start_, unit->h_start_,
                        conv_param, deconv_param);
    } else {
      float16_t *tmp_buf = (float16_t *)unit->tmp_buffer_ + task_id * deconv_param->oc_div_ * unit->w_size_ *
                                                              unit->h_size_ * DECONV_WINOGRAD_DEFAULT_TILE * C8NUM;
      DeConvWgCalCommFp16(tile_in, tile_out, (float16_t *)unit->weight_, tmp_buf, unit->h_start_, unit->w_start_,
                          unit->h_size_, unit->w_size_, conv_param, deconv_param);
    }
  }
  return;
}

void DeconvWgPostFp16(const float16_t *tile_out, float16_t *nc8hw8_output, const ConvParameter *conv_param,
                      const DeConvParam *deconv_param, int calculate_count, int tile_index) {
  NNACL_CHECK_ZERO_RETURN(deconv_param->in_tile_w_count_);
  /* merge */
  int src_unit_stride = deconv_param->oc_up_ * DECONV_WINOGRAD_DEFAULT_TILE;

  int src_stride = DECONV_WINOGRAD_DEFAULT_TILE * C8NUM;
  int dst_stride = conv_param->output_w_ * conv_param->output_h_ * C8NUM;

  for (int index = 0; index < calculate_count; ++index) {
    const float16_t *src_start = tile_out + index * C8NUM;

    int plane_index = tile_index * DECONV_WINOGRAD_DEFAULT_TILE + index;
    int w_unit_index = plane_index % deconv_param->in_tile_w_count_;
    int h_unit_index = plane_index / deconv_param->in_tile_w_count_;
    int w_start = w_unit_index * DECONV_WINOGRAD_DEFAULT_UNIT * conv_param->stride_w_ - conv_param->pad_l_;
    int h_start = h_unit_index * DECONV_WINOGRAD_DEFAULT_UNIT * conv_param->stride_h_ - conv_param->pad_u_;
    float16_t *dst_start = nc8hw8_output + h_start * conv_param->output_w_ * C8NUM + w_start * C8NUM;

    int merge_w_start = MSMAX(-w_start, 0);
    int merge_h_start = MSMAX(-h_start, 0);
    int merge_h_end = MSMIN(deconv_param->out_tile_h_, conv_param->output_h_ - h_start);
    int merge_w_end = MSMIN(deconv_param->out_tile_w_, conv_param->output_w_ - w_start);

    for (int hi = merge_h_start; hi < merge_h_end; hi++) {
      for (int wi = merge_w_start; wi < merge_w_end; wi++) {
        const float16_t *src = src_start + (hi * deconv_param->out_tile_w_ + wi) * src_unit_stride;
        float16_t *dst = dst_start + (hi * conv_param->output_w_ + wi) * C8NUM;
        DeConvWgMergeFp16(src, dst, src_stride, dst_stride, deconv_param->oc_div_);
      }
    }
  }
}

#ifndef ENABLE_ARM64
void WinogradTransLeftFp16(const float16_t *S, const float16_t *B, float16_t *M, size_t w, size_t h, size_t k,
                           size_t length) {
  const int unitStep = C8NUM * length;
  for (int y = 0; y < h; ++y) {
    float16_t *dstY = M + y * w * unitStep;
    for (int x = 0; x < w; ++x) {
      float16_t *dstX = dstY + x * unitStep;
      const float16_t *srcX = S + x * unitStep;
      memset(dstX, 0, unitStep * sizeof(float16_t));
      for (int i = 0; i < k; ++i) {
        float16_t b = B[i * h + y];
        const float16_t *srcY = srcX + i * w * unitStep;
        if (0.0f == b) {
          continue;
        }
        for (int j = 0; j < unitStep; ++j) {
          dstX[j] += srcY[j] * b;
        }
      }
    }
  }
}

void WinogradTransRightFp16(const float16_t *S, const float16_t *B, float16_t *M, size_t w, size_t h, size_t k,
                            size_t length) {
  const int unitStep = C8NUM * length;
  for (int y = 0; y < h; ++y) {
    float16_t *dstY = M + y * w * unitStep;
    const float16_t *srcY = S + y * k * unitStep;

    for (int x = 0; x < w; ++x) {
      float16_t *dstX = dstY + x * unitStep;
      memset(dstX, 0, unitStep * sizeof(float16_t));
      for (int i = 0; i < k; ++i) {
        const float16_t *srcX = srcY + i * unitStep;
        float16_t b = B[i * h + x];
        if (0.0f == b) {
          continue;
        }
        for (int j = 0; j < unitStep; ++j) {
          dstX[j] += srcX[j] * b;
        }
      }
    }
  }
}

void TiledC8MatmulFp16(float16_t *dst, const float16_t *src, const float16_t *weight, size_t cal_num, size_t ic8,
                       size_t oc8) {
  int dx, sz, dz;
  int src_depth_step = C8NUM * DECONV_WINOGRAD_DEFAULT_TILE;
  for (dz = 0; dz < oc8; ++dz) {
    float16_t *dst_z = dst + dz * cal_num;
    const float16_t *weight_dz = weight + dz * ic8 * C64NUM;
    for (dx = 0; dx < DECONV_WINOGRAD_DEFAULT_TILE; ++dx) {
      float16_t *dst_x = dst_z + dx * C8NUM;
      float16x8_t dst_tmp = vdupq_n_f16(0.0f);
      const float16_t *src_dx = src + C8NUM * dx;
      for (sz = 0; sz < ic8; ++sz) {
        const float16_t *src_z = src_dx + sz * src_depth_step;
        const float16_t *weight_z = weight_dz + sz * C64NUM;
        for (int i = 0; i < C8NUM; ++i) {
          for (int j = 0; j < C8NUM; ++j) {
            dst_tmp[j] += src_z[i] * weight_z[C8NUM * i + j];
          }
        }
      }
      vst1q_f16(dst_x, dst_tmp);
    }
  }
}
#endif

void WinogradTransLeftFp16(const float16_t *S, const float16_t *B, float16_t *M, size_t w, size_t h, size_t k,
                           size_t length) {
#define MS_FMAQ_F16_FUN(src1, src2, src3) vfmaq_f16(src3, src1, src2)
  size_t len_c8 = length * C8NUM;
  size_t S_step = length * w * C8NUM;
  for (int h1 = 0; h1 < h; ++h1) {
    const float16_t *SW = S;
    memset(M, 0, len_c8 * w * sizeof(float16_t));
    for (int w_tmp = w; w_tmp > 0; --w_tmp) {
      const float16_t *SK = SW;
      const float16_t *BK = B;
      int k_tmp = k;
      for (; k_tmp >= C8NUM; k_tmp -= C8NUM) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        float16x8_t k2 = vdupq_n_f16(*(BK + h));
        float16x8_t k3 = vdupq_n_f16(*(BK + C2NUM * h));
        float16x8_t k4 = vdupq_n_f16(*(BK + C3NUM * h));
        float16x8_t k5 = vdupq_n_f16(*(BK + C4NUM * h));
        float16x8_t k6 = vdupq_n_f16(*(BK + C5NUM * h));
        float16x8_t k7 = vdupq_n_f16(*(BK + C6NUM * h));
        float16x8_t k8 = vdupq_n_f16(*(BK + C7NUM * h));
        BK += C8NUM * h;
        for (int len_tmp = length; len_tmp > 0; --len_tmp, M += C8NUM, SK += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          float16x8_t s2 = vld1q_f16(SK + S_step);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          float16x8_t s3 = vld1q_f16(SK + C2NUM * S_step);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          float16x8_t s4 = vld1q_f16(SK + C3NUM * S_step);
          M2 = MS_FMAQ_F16_FUN(s4, k4, M2);
          float16x8_t s5 = vld1q_f16(SK + C4NUM * S_step);
          M1 = MS_FMAQ_F16_FUN(s5, k5, M1);
          float16x8_t s6 = vld1q_f16(SK + C5NUM * S_step);
          M2 = MS_FMAQ_F16_FUN(s6, k6, M2);
          float16x8_t s7 = vld1q_f16(SK + C6NUM * S_step);
          M1 = MS_FMAQ_F16_FUN(s7, k7, M1);
          float16x8_t s8 = vld1q_f16(SK + C7NUM * S_step);
          M2 = MS_FMAQ_F16_FUN(s8, k8, M2);
          M1 = vaddq_f16(M1, M2);
          vst1q_f16(M, M1);
        }
        M -= len_c8;
        SK += C8NUM * S_step - len_c8;
      }
      for (; k_tmp >= C4NUM; k_tmp -= C4NUM) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        float16x8_t k2 = vdupq_n_f16(*(BK + h));
        float16x8_t k3 = vdupq_n_f16(*(BK + C2NUM * h));
        float16x8_t k4 = vdupq_n_f16(*(BK + C3NUM * h));
        BK += C4NUM * h;
        int len_tmp = length;
        for (; len_tmp >= C2NUM; len_tmp -= C2NUM, SK += C16NUM, M += C16NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t M3 = vld1q_f16(M + C8NUM);
          float16x8_t M4 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          float16x8_t s11 = vld1q_f16(SK + C8NUM);
          float16x8_t s2 = vld1q_f16(SK + S_step);
          float16x8_t s22 = vld1q_f16(SK + S_step + C8NUM);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          M3 = MS_FMAQ_F16_FUN(s11, k1, M3);
          M4 = MS_FMAQ_F16_FUN(s22, k2, M4);
          float16x8_t s3 = vld1q_f16(SK + C2NUM * S_step);
          float16x8_t s33 = vld1q_f16(SK + C2NUM * S_step + C8NUM);
          float16x8_t s4 = vld1q_f16(SK + C3NUM * S_step);
          float16x8_t s44 = vld1q_f16(SK + C3NUM * S_step + C8NUM);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          M2 = MS_FMAQ_F16_FUN(s4, k4, M2);
          M3 = MS_FMAQ_F16_FUN(s33, k3, M3);
          M4 = MS_FMAQ_F16_FUN(s44, k4, M4);
          M1 = vaddq_f16(M1, M2);
          M4 = vaddq_f16(M3, M4);
          vst1q_f16(M, M1);
          vst1q_f16(M + C8NUM, M4);
        }
        for (; len_tmp > 0; len_tmp--, SK += C8NUM, M += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          float16x8_t s2 = vld1q_f16(SK + S_step);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          float16x8_t s3 = vld1q_f16(SK + C2NUM * S_step);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          float16x8_t s4 = vld1q_f16(SK + C3NUM * S_step);
          M2 = MS_FMAQ_F16_FUN(s4, k4, M2);
          M1 = vaddq_f16(M1, M2);
          vst1q_f16(M, M1);
        }
        M -= len_c8;
        SK += C4NUM * S_step - len_c8;
      }
      for (; k_tmp >= C3NUM; k_tmp -= C3NUM) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        float16x8_t k2 = vdupq_n_f16(*(BK + h));
        float16x8_t k3 = vdupq_n_f16(*(BK + C2NUM * h));
        BK += C3NUM * h;
        int len_tmp = length;
        for (; len_tmp >= C3NUM; len_tmp -= C3NUM, SK += C24NUM, M += C24NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t M3 = vld1q_f16(M + C8NUM);
          float16x8_t M4 = vdupq_n_f16(0.0f);
          float16x8_t M5 = vld1q_f16(M + C16NUM);
          float16x8_t M6 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          float16x8_t s2 = vld1q_f16(SK + S_step);
          float16x8_t s11 = vld1q_f16(SK + C8NUM);
          float16x8_t s22 = vld1q_f16(SK + S_step + C8NUM);
          float16x8_t s111 = vld1q_f16(SK + C16NUM);
          float16x8_t s222 = vld1q_f16(SK + S_step + C16NUM);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          M3 = MS_FMAQ_F16_FUN(s11, k1, M3);
          M4 = MS_FMAQ_F16_FUN(s22, k2, M4);
          M5 = MS_FMAQ_F16_FUN(s111, k1, M5);
          M6 = MS_FMAQ_F16_FUN(s222, k2, M6);
          float16x8_t s3 = vld1q_f16(SK + C2NUM * S_step);
          float16x8_t s33 = vld1q_f16(SK + C2NUM * S_step + C8NUM);
          float16x8_t s333 = vld1q_f16(SK + C2NUM * S_step + C16NUM);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          M3 = MS_FMAQ_F16_FUN(s33, k3, M3);
          M5 = MS_FMAQ_F16_FUN(s333, k3, M5);
          M1 = vaddq_f16(M1, M2);
          M3 = vaddq_f16(M3, M4);
          M5 = vaddq_f16(M5, M6);
          vst1q_f16(M, M1);
          vst1q_f16(M + C8NUM, M3);
          vst1q_f16(M + C16NUM, M5);
        }
        for (; len_tmp > 0; len_tmp--, SK += C8NUM, M += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          float16x8_t s2 = vld1q_f16(SK + S_step);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          float16x8_t s3 = vld1q_f16(SK + C2NUM * S_step);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          M1 = vaddq_f16(M1, M2);
          vst1q_f16(M, M1);
        }
        M -= len_c8;
        SK += C3NUM * S_step - len_c8;
      }
      for (; k_tmp > 0; k_tmp -= 1) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        BK += h;
        for (int len_tmp = length; len_tmp > 0; --len_tmp, SK += C8NUM, M += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t s0 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s0, k1, M1);
          vst1q_f16(M, M1);
        }
        M -= len_c8;
        SK += S_step - len_c8;
      }
      SW += len_c8;
      M += len_c8;
    }
    B += 1;
  }
}

void WinogradTransRightFp16(const float16_t *S, const float16_t *B, float16_t *M, size_t w, size_t h, size_t k,
                            size_t length) {
  size_t len_c8 = length * C8NUM, k_step = len_c8 * k;
  for (int h1 = 0; h1 < h; ++h1, S += k_step) {
    const float16_t *BW = B;
    memset(M, 0, len_c8 * w * sizeof(float16_t));
    for (int ww = 0; ww < w; ++ww, BW += 1, M += len_c8) {
      const float16_t *SK = S, *BK = BW;
      int k_tmp = k;
      for (; k_tmp >= C8NUM; k_tmp -= C8NUM, M -= len_c8) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        float16x8_t k2 = vdupq_n_f16(*(BK + h));
        float16x8_t k3 = vdupq_n_f16(*(BK + C2NUM * h));
        float16x8_t k4 = vdupq_n_f16(*(BK + C3NUM * h));
        float16x8_t k5 = vdupq_n_f16(*(BK + C4NUM * h));
        float16x8_t k6 = vdupq_n_f16(*(BK + C5NUM * h));
        float16x8_t k7 = vdupq_n_f16(*(BK + C6NUM * h));
        float16x8_t k8 = vdupq_n_f16(*(BK + C7NUM * h));
        BK += C8NUM * h;
        const float16_t *S2 = SK + len_c8, *S3 = S2 + len_c8;
        const float16_t *S4 = S3 + len_c8, *S5 = S4 + len_c8;
        const float16_t *S6 = S5 + len_c8, *S7 = S6 + len_c8, *S8 = S7 + len_c8;
        for (int len_tmp = length; len_tmp > 0; --len_tmp, M += C8NUM, SK += C8NUM, S2 += C8NUM, S3 += C8NUM,
                 S4 += C8NUM, S5 += C8NUM, S6 += C8NUM, S7 += C8NUM, S8 += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          float16x8_t s2 = vld1q_f16(S2);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          float16x8_t s3 = vld1q_f16(S3);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          float16x8_t s4 = vld1q_f16(S4);
          M2 = MS_FMAQ_F16_FUN(s4, k4, M2);
          float16x8_t s5 = vld1q_f16(S5);
          M1 = MS_FMAQ_F16_FUN(s5, k5, M1);
          float16x8_t s6 = vld1q_f16(S6);
          M2 = MS_FMAQ_F16_FUN(s6, k6, M2);
          float16x8_t s7 = vld1q_f16(S7);
          M1 = MS_FMAQ_F16_FUN(s7, k7, M1);
          float16x8_t s8 = vld1q_f16(S8);
          M2 = MS_FMAQ_F16_FUN(s8, k8, M2);
          M1 = vaddq_f16(M1, M2);
          vst1q_f16(M, M1);
        }
        SK = S7;
      }
      for (; k_tmp >= C4NUM; k_tmp -= C4NUM, M -= len_c8) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        float16x8_t k2 = vdupq_n_f16(*(BK + h));
        float16x8_t k3 = vdupq_n_f16(*(BK + C2NUM * h));
        float16x8_t k4 = vdupq_n_f16(*(BK + C3NUM * h));
        BK += C4NUM * h;
        const float16_t *S2 = SK + len_c8;
        const float16_t *S3 = S2 + len_c8;
        const float16_t *S4 = S3 + len_c8;
        int len_tmp = length;
        for (; len_tmp >= C2NUM;
             len_tmp -= C2NUM, M += C16NUM, SK += C16NUM, S2 += C16NUM, S3 += C16NUM, S4 += C16NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t M3 = vld1q_f16(M + C8NUM);
          float16x8_t M4 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          float16x8_t s2 = vld1q_f16(S2);
          float16x8_t s11 = vld1q_f16(SK + C8NUM);
          float16x8_t s22 = vld1q_f16(S2 + C8NUM);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          M3 = MS_FMAQ_F16_FUN(s11, k1, M3);
          M4 = MS_FMAQ_F16_FUN(s22, k2, M4);

          float16x8_t s3 = vld1q_f16(S3);
          float16x8_t s4 = vld1q_f16(S4);
          float16x8_t s33 = vld1q_f16(S3 + C8NUM);
          float16x8_t s44 = vld1q_f16(S4 + C8NUM);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          M2 = MS_FMAQ_F16_FUN(s4, k4, M2);
          M3 = MS_FMAQ_F16_FUN(s33, k3, M3);
          M4 = MS_FMAQ_F16_FUN(s44, k4, M4);

          M1 = vaddq_f16(M1, M2);
          M3 = vaddq_f16(M3, M4);
          vst1q_f16(M, M1);
          vst1q_f16(M + C8NUM, M3);
        }
        for (; len_tmp > 0; len_tmp--, M += C8NUM, SK += C8NUM, S2 += C8NUM, S3 += C8NUM, S4 += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          float16x8_t s2 = vld1q_f16(S2);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          float16x8_t s3 = vld1q_f16(S3);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          float16x8_t s4 = vld1q_f16(S4);
          M2 = MS_FMAQ_F16_FUN(s4, k4, M2);
          M1 = vaddq_f16(M1, M2);
          vst1q_f16(M, M1);
        }
        SK = S4;
      }
      for (; k_tmp >= C3NUM; k_tmp -= C3NUM, M -= len_c8) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        float16x8_t k2 = vdupq_n_f16(*(BK + h));
        float16x8_t k3 = vdupq_n_f16(*(BK + C2NUM * h));
        BK += C3NUM * h;
        const float16_t *S2 = SK + len_c8;
        const float16_t *S3 = S2 + len_c8;
        int len_tmp = length;
        for (; len_tmp >= C3NUM; len_tmp -= C3NUM, M += C24NUM, SK += C24NUM, S2 += C24NUM, S3 += C24NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t M3 = vld1q_f16(M + C8NUM);
          float16x8_t M4 = vdupq_n_f16(0.0f);
          float16x8_t M5 = vld1q_f16(M + C16NUM);
          float16x8_t M6 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          float16x8_t s2 = vld1q_f16(S2);
          float16x8_t s11 = vld1q_f16(SK + C8NUM);
          float16x8_t s22 = vld1q_f16(S2 + C8NUM);
          float16x8_t s111 = vld1q_f16(SK + C16NUM);
          float16x8_t s222 = vld1q_f16(S2 + C16NUM);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          M3 = MS_FMAQ_F16_FUN(s11, k1, M3);
          M4 = MS_FMAQ_F16_FUN(s22, k2, M4);
          M5 = MS_FMAQ_F16_FUN(s111, k1, M5);
          M6 = MS_FMAQ_F16_FUN(s222, k2, M6);
          float16x8_t s3 = vld1q_f16(S3);
          float16x8_t s33 = vld1q_f16(S3 + C8NUM);
          float16x8_t s333 = vld1q_f16(S3 + C16NUM);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          M3 = MS_FMAQ_F16_FUN(s33, k3, M3);
          M5 = MS_FMAQ_F16_FUN(s333, k3, M5);
          M1 = vaddq_f16(M1, M2);
          M3 = vaddq_f16(M3, M4);
          M5 = vaddq_f16(M6, M5);
          vst1q_f16(M, M1);
          vst1q_f16(M + C8NUM, M3);
          vst1q_f16(M + C16NUM, M5);
        }
        for (; len_tmp > 0; len_tmp--, M += C8NUM, SK += C8NUM, S2 += C8NUM, S3 += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t M2 = vdupq_n_f16(0.0f);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          float16x8_t s2 = vld1q_f16(S2);
          M2 = MS_FMAQ_F16_FUN(s2, k2, M2);
          float16x8_t s3 = vld1q_f16(S3);
          M1 = MS_FMAQ_F16_FUN(s3, k3, M1);
          M1 = vaddq_f16(M1, M2);
          vst1q_f16(M, M1);
        }
        SK = S3;
      }
      for (; k_tmp >= 1; k_tmp -= 1, M -= len_c8) {
        float16x8_t k1 = vdupq_n_f16(*BK);
        BK += h;
        for (int len_tmp = length; len_tmp > 0; --len_tmp, M += C8NUM, SK += C8NUM) {
          float16x8_t M1 = vld1q_f16(M);
          float16x8_t s1 = vld1q_f16(SK);
          M1 = MS_FMAQ_F16_FUN(s1, k1, M1);
          vst1q_f16(M, M1);
        }
      }
    }
  }
}

void TiledC8MatmulFp16(float16_t *dst, const float16_t *src, const float16_t *weight, size_t cal_num, size_t ic8,
                       size_t oc8) {
  const float16_t *src_tmp = src;
  for (int i = 0; i < oc8; ++i) {
    src = src_tmp;
    float16x8_t dst1 = vdupq_n_f16(0.0f);
    float16x8_t dst2 = vdupq_n_f16(0.0f);
    float16x8_t dst3 = vdupq_n_f16(0.0f);
    float16x8_t dst4 = vdupq_n_f16(0.0f);
    float16x8_t dst5 = vdupq_n_f16(0.0f);
    float16x8_t dst6 = vdupq_n_f16(0.0f);
    float16x8_t dst7 = vdupq_n_f16(0.0f);
    float16x8_t dst8 = vdupq_n_f16(0.0f);
    for (size_t ic8_tmp = 0; ic8_tmp < ic8; ++ic8_tmp) {
      float16x8_t src1 = vld1q_f16(src);
      float16x8_t src2 = vld1q_f16(src + C8NUM);
      float16x8_t src3 = vld1q_f16(src + C16NUM);
      float16x8_t src4 = vld1q_f16(src + C24NUM);
      float16x8_t src5 = vld1q_f16(src + C32NUM);
      float16x8_t src6 = vld1q_f16(src + C40NUM);
      float16x8_t src7 = vld1q_f16(src + C48NUM);
      float16x8_t src8 = vld1q_f16(src + C56NUM);
      float16x8_t weight_data0 = vld1q_f16(weight);
      dst1 = vfmaq_n_f16(dst1, weight_data0, src1[0]);
      dst2 = vfmaq_n_f16(dst2, weight_data0, src2[0]);
      dst3 = vfmaq_n_f16(dst3, weight_data0, src3[0]);
      dst4 = vfmaq_n_f16(dst4, weight_data0, src4[0]);
      dst5 = vfmaq_n_f16(dst5, weight_data0, src5[0]);
      dst6 = vfmaq_n_f16(dst6, weight_data0, src6[0]);
      dst7 = vfmaq_n_f16(dst7, weight_data0, src7[0]);
      dst8 = vfmaq_n_f16(dst8, weight_data0, src8[0]);

      float16x8_t weight_data1 = vld1q_f16(weight + C8NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data1, src1[1]);
      dst2 = vfmaq_n_f16(dst2, weight_data1, src2[1]);
      dst3 = vfmaq_n_f16(dst3, weight_data1, src3[1]);
      dst4 = vfmaq_n_f16(dst4, weight_data1, src4[1]);
      dst5 = vfmaq_n_f16(dst5, weight_data1, src5[1]);
      dst6 = vfmaq_n_f16(dst6, weight_data1, src6[1]);
      dst7 = vfmaq_n_f16(dst7, weight_data1, src7[1]);
      dst8 = vfmaq_n_f16(dst8, weight_data1, src8[1]);

      float16x8_t weight_data2 = vld1q_f16(weight + C16NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data2, src1[2]);
      dst2 = vfmaq_n_f16(dst2, weight_data2, src2[2]);
      dst3 = vfmaq_n_f16(dst3, weight_data2, src3[2]);
      dst4 = vfmaq_n_f16(dst4, weight_data2, src4[2]);
      dst5 = vfmaq_n_f16(dst5, weight_data2, src5[2]);
      dst6 = vfmaq_n_f16(dst6, weight_data2, src6[2]);
      dst7 = vfmaq_n_f16(dst7, weight_data2, src7[2]);
      dst8 = vfmaq_n_f16(dst8, weight_data2, src8[2]);

      float16x8_t weight_data3 = vld1q_f16(weight + C24NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data3, src1[3]);
      dst2 = vfmaq_n_f16(dst2, weight_data3, src2[3]);
      dst3 = vfmaq_n_f16(dst3, weight_data3, src3[3]);
      dst4 = vfmaq_n_f16(dst4, weight_data3, src4[3]);
      dst5 = vfmaq_n_f16(dst5, weight_data3, src5[3]);
      dst6 = vfmaq_n_f16(dst6, weight_data3, src6[3]);
      dst7 = vfmaq_n_f16(dst7, weight_data3, src7[3]);
      dst8 = vfmaq_n_f16(dst8, weight_data3, src8[3]);

      float16x8_t weight_data4 = vld1q_f16(weight + C32NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data4, src1[4]);
      dst2 = vfmaq_n_f16(dst2, weight_data4, src2[4]);
      dst3 = vfmaq_n_f16(dst3, weight_data4, src3[4]);
      dst4 = vfmaq_n_f16(dst4, weight_data4, src4[4]);
      dst5 = vfmaq_n_f16(dst5, weight_data4, src5[4]);
      dst6 = vfmaq_n_f16(dst6, weight_data4, src6[4]);
      dst7 = vfmaq_n_f16(dst7, weight_data4, src7[4]);
      dst8 = vfmaq_n_f16(dst8, weight_data4, src8[4]);

      float16x8_t weight_data5 = vld1q_f16(weight + C40NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data5, src1[5]);
      dst2 = vfmaq_n_f16(dst2, weight_data5, src2[5]);
      dst3 = vfmaq_n_f16(dst3, weight_data5, src3[5]);
      dst4 = vfmaq_n_f16(dst4, weight_data5, src4[5]);
      dst5 = vfmaq_n_f16(dst5, weight_data5, src5[5]);
      dst6 = vfmaq_n_f16(dst6, weight_data5, src6[5]);
      dst7 = vfmaq_n_f16(dst7, weight_data5, src7[5]);
      dst8 = vfmaq_n_f16(dst8, weight_data5, src8[5]);

      float16x8_t weight_data6 = vld1q_f16(weight + C48NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data6, src1[6]);
      dst2 = vfmaq_n_f16(dst2, weight_data6, src2[6]);
      dst3 = vfmaq_n_f16(dst3, weight_data6, src3[6]);
      dst4 = vfmaq_n_f16(dst4, weight_data6, src4[6]);
      dst5 = vfmaq_n_f16(dst5, weight_data6, src5[6]);
      dst6 = vfmaq_n_f16(dst6, weight_data6, src6[6]);
      dst7 = vfmaq_n_f16(dst7, weight_data6, src7[6]);
      dst8 = vfmaq_n_f16(dst8, weight_data6, src8[6]);

      float16x8_t weight_data7 = vld1q_f16(weight + C56NUM);
      dst1 = vfmaq_n_f16(dst1, weight_data7, src1[7]);
      dst2 = vfmaq_n_f16(dst2, weight_data7, src2[7]);
      dst3 = vfmaq_n_f16(dst3, weight_data7, src3[7]);
      dst4 = vfmaq_n_f16(dst4, weight_data7, src4[7]);
      dst5 = vfmaq_n_f16(dst5, weight_data7, src5[7]);
      dst6 = vfmaq_n_f16(dst6, weight_data7, src6[7]);
      dst7 = vfmaq_n_f16(dst7, weight_data7, src7[7]);
      dst8 = vfmaq_n_f16(dst8, weight_data7, src8[7]);

      src += C64NUM;
      weight += C64NUM;
    }
    vst1q_f16(dst, dst1);
    vst1q_f16(dst + C8NUM, dst2);
    vst1q_f16(dst + C16NUM, dst3);
    vst1q_f16(dst + C24NUM, dst4);
    vst1q_f16(dst + C32NUM, dst5);
    vst1q_f16(dst + C40NUM, dst6);
    vst1q_f16(dst + C48NUM, dst7);
    vst1q_f16(dst + C56NUM, dst8);
    dst += cal_num;
  }
}
