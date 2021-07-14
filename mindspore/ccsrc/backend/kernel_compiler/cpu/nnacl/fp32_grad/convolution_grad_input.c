/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "nnacl/fp32_grad/convolution_grad_input.h"
#include "nnacl/errorcode.h"
#ifdef ENABLE_ARM
#include <arm_neon.h>
#endif


static int ConvDwInputGrad16(const float *dy, const float *w, float *dx, int start, int end,
                            const ConvParameter *conv_param) {
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int out_h = conv_param->output_h_;
  int out_ch = conv_param->output_channel_;
  int in_ch = conv_param->input_channel_;
  int out_spatial = conv_param->output_h_ * conv_param->output_w_;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int k_spatial = k_h * k_w;
  int batch = conv_param->input_batch_;
  int in_size = in_h * in_w * in_ch;
  int out_size = out_h * out_w * out_ch;

  int j = start;
  for (; j <= (end - C16NUM); j += C16NUM) {
    float *c = dx + j;
    const float *mat_b[C16NUM];
    for (int j_i = 0; j_i < C16NUM; j_i++) {
      mat_b[j_i] = w + (j + j_i) * k_spatial;
    }

    for (int si = 0; si < out_spatial; si++) {
      const float *a = dy + j + si * out_ch;
      int output_row = (si) / out_w;
      int output_col = (si) % out_w;
      int row_stride_offset = -conv_param->pad_u_ + output_row * conv_param->stride_h_;
      int col_stride_offset = -conv_param->pad_l_ + output_col * conv_param->stride_w_;
      for (int k = 0; k < k_spatial; k++) {
        int kernel_row = k / k_w;
        int kernel_col = k % k_w;
        int input_row = kernel_row * conv_param->dilation_h_ + row_stride_offset;
        int input_col = kernel_col * conv_param->dilation_w_ + col_stride_offset;
        if (((unsigned)(input_row) < (unsigned)(in_h)) && ((unsigned)(input_col) < (unsigned)(in_w))) {
          int offset = (input_row * in_w + input_col) * in_ch;
#ifdef ENABLE_ARM
          float32x4_t mat_b0 = {mat_b[0][k], mat_b[1][k], mat_b[2][k], mat_b[3][k]};
          float32x4_t mat_b1 = {mat_b[4][k], mat_b[5][k], mat_b[6][k], mat_b[7][k]};
          float32x4_t mat_b2 = {mat_b[8][k], mat_b[9][k], mat_b[10][k], mat_b[11][k]};
          float32x4_t mat_b3 = {mat_b[12][k], mat_b[13][k], mat_b[14][k], mat_b[15][k]};
          for (int b = 0; b < batch; b++) {
            int dx_offset = b * in_size + offset;
            int dy_offset = b * out_size;
            float32x4_t mat_c0 = vld1q_f32(c + dx_offset);
            float32x4_t mat_a0 = vld1q_f32(a + dy_offset);
            mat_c0 = vmlaq_f32(mat_c0, mat_b0, mat_a0);
            vst1q_f32(c + dx_offset, mat_c0);

            float32x4_t mat_c1 = vld1q_f32(c + dx_offset + 4);
            float32x4_t mat_a1 = vld1q_f32(a + dy_offset + 4);
            mat_c1 = vmlaq_f32(mat_c1, mat_b1, mat_a1);
            vst1q_f32(c + dx_offset + 4, mat_c1);

            float32x4_t mat_c2 = vld1q_f32(c + dx_offset + 8);
            float32x4_t mat_a2 = vld1q_f32(a + dy_offset + 8);
            mat_c2 = vmlaq_f32(mat_c2, mat_b2, mat_a2);
            vst1q_f32(c + dx_offset + 8, mat_c2);

            float32x4_t mat_c3 = vld1q_f32(c + dx_offset + 12);
            float32x4_t mat_a3 = vld1q_f32(a + dy_offset + 12);
            mat_c3 = vmlaq_f32(mat_c3, mat_b3, mat_a3);
            vst1q_f32(c + dx_offset + 12, mat_c3);
          }
#else
          for (int b = 0; b < batch; b++) {
            int dx_offset = b * in_size + offset;
            int dy_offset = b * out_size;
            for (int j_i = 0; j_i < C16NUM; j_i++) {
              c[dx_offset + j_i] += a[dy_offset + j_i] * mat_b[j_i][k];
            }
          }
#endif
        }
      }
    }
  }
  return j;
}

static int ConvDwInputGrad8(const float *dy, const float *w, float *dx, int start, int end,
                            const ConvParameter *conv_param) {
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int out_h = conv_param->output_h_;
  int out_ch = conv_param->output_channel_;
  int in_ch = conv_param->input_channel_;
  int out_spatial = conv_param->output_h_ * conv_param->output_w_;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int k_spatial = k_h * k_w;
  int batch = conv_param->input_batch_;
  int in_size = in_h * in_w * in_ch;
  int out_size = out_h * out_w * out_ch;

  int j = start;
  for (; j <= (end - C8NUM); j += C8NUM) {
    float *c = dx + j;
    const float *mat_b[C8NUM];
    for (int j_i = 0; j_i < C8NUM; j_i++) {
      mat_b[j_i] = w + (j + j_i) * k_spatial;
    }

    for (int si = 0; si < out_spatial; si++) {
      const float *a = dy + j + si * out_ch;
      int output_row = (si) / out_w;
      int output_col = (si) % out_w;
      int row_stride_offset = -conv_param->pad_u_ + output_row * conv_param->stride_h_;
      int col_stride_offset = -conv_param->pad_l_ + output_col * conv_param->stride_w_;
      for (int k = 0; k < k_spatial; k++) {
        int kernel_row = k / k_w;
        int kernel_col = k % k_w;
        int input_row = kernel_row * conv_param->dilation_h_ + row_stride_offset;
        int input_col = kernel_col * conv_param->dilation_w_ + col_stride_offset;
        if (((unsigned)(input_row) < (unsigned)(in_h)) && ((unsigned)(input_col) < (unsigned)(in_w))) {
          int offset = (input_row * in_w + input_col) * in_ch;
#ifdef ENABLE_ARM
          float32x4_t mat_b0 = {mat_b[0][k], mat_b[1][k], mat_b[2][k], mat_b[3][k]};
          float32x4_t mat_b1 = {mat_b[4][k], mat_b[5][k], mat_b[6][k], mat_b[7][k]};
          for (int b = 0; b < batch; b++) {
            int dx_offset = b * in_size + offset;
            int dy_offset = b * out_size;
            float32x4_t mat_c0 = vld1q_f32(c + dx_offset);
            float32x4_t mat_c1 = vld1q_f32(c + dx_offset + 4);

            float32x4_t mat_a0 = vld1q_f32(a + dy_offset);
            float32x4_t mat_a1 = vld1q_f32(a + dy_offset + 4);
            
            mat_c0 = vmlaq_f32(mat_c0, mat_b0, mat_a0);
            vst1q_f32(c + dx_offset, mat_c0);

            mat_c1 = vmlaq_f32(mat_c1, mat_b1, mat_a1);
            vst1q_f32(c + dx_offset + 4, mat_c1);
          }
#else
          for (int b = 0; b < batch; b++) {
            int dx_offset = b * in_size + offset;
            int dy_offset = b * out_size;
            for (int j_i = 0; j_i < C8NUM; j_i++) {
              c[dx_offset + j_i] += a[dy_offset + j_i] * mat_b[j_i][k];
            }
          }
#endif
        }
      }
    }
  }
  return j;
}

static int ConvDwInputGrad4(const float *dy, const float *w, float *dx, int start, int end,
                            const ConvParameter *conv_param) {
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int out_h = conv_param->output_h_;
  int out_ch = conv_param->output_channel_;
  int in_ch = conv_param->input_channel_;
  int out_spatial = conv_param->output_h_ * conv_param->output_w_;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int k_spatial = k_h * k_w;
  int batch = conv_param->input_batch_;
  int in_size = in_h * in_w * in_ch;
  int out_size = out_h * out_w * out_ch;

  int j = start;
  for (; j <= (end - C4NUM); j += C4NUM) {
    float *c = dx + j;
    const float *mat_b_0 = w + (j + 0) * k_spatial;
    const float *mat_b_1 = w + (j + 1) * k_spatial;
    const float *mat_b_2 = w + (j + 2) * k_spatial;
    const float *mat_b_3 = w + (j + 3) * k_spatial;

    for (int si = 0; si < out_spatial; si++) {
      const float *a = dy + j + si * out_ch;
      int output_row = (si) / out_w;
      int output_col = (si) % out_w;
      int row_stride_offset = -conv_param->pad_u_ + output_row * conv_param->stride_h_;
      int col_stride_offset = -conv_param->pad_l_ + output_col * conv_param->stride_w_;
      for (int k = 0; k < k_spatial; k++) {
        int kernel_row = k / k_w;
        int kernel_col = k % k_w;
        int input_row = kernel_row * conv_param->dilation_h_ + row_stride_offset;
        int input_col = kernel_col * conv_param->dilation_w_ + col_stride_offset;
        if (((unsigned)(input_row) < (unsigned)(in_h)) && ((unsigned)(input_col) < (unsigned)(in_w))) {
          int offset = (input_row * in_w + input_col) * in_ch;
#ifdef ENABLE_ARM
          float32x4_t mat_b = {mat_b_0[k], mat_b_1[k], mat_b_2[k], mat_b_3[k]};
          for (int b = 0; b < batch; b++) {
            int dx_offset = b * in_size + offset;
            int dy_offset = b * out_size;
            float32x4_t mat_c = vld1q_f32(c + dx_offset);
            float32x4_t mat_a = vld1q_f32(a + dy_offset);
            mat_c = vmlaq_f32(mat_c, mat_b, mat_a);
            vst1q_f32(c + dx_offset, mat_c);
          }
#else
          for (int b = 0; b < batch; b++) {
            int dx_offset = b * in_size + offset;
            int dy_offset = b * out_size;
            c[dx_offset + 0] += a[dy_offset + 0] * mat_b_0[k];
            c[dx_offset + 1] += a[dy_offset + 1] * mat_b_1[k];
            c[dx_offset + 2] += a[dy_offset + 2] * mat_b_2[k];
            c[dx_offset + 3] += a[dy_offset + 3] * mat_b_3[k];
          }
#endif
        }
      }
    }
  }
  return j;
}

int ConvDwInputGrad(const float *dy, const float *w, float *dx, int start, int count, const ConvParameter *conv_param) {
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_w = conv_param->output_w_;
  int out_ch = conv_param->output_channel_;
  int in_ch = conv_param->input_channel_;
  int out_spatial = conv_param->output_h_ * conv_param->output_w_;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int k_spatial = k_h * k_w;
  int end = start + count;

  int j = start;
  j = ConvDwInputGrad16(dy, w, dx, j, end, conv_param);
  j = ConvDwInputGrad8(dy, w, dx, j, end, conv_param);
  j = ConvDwInputGrad4(dy, w, dx, j, end, conv_param);

  for (; j < end; j++) {
    float *c = dx + j;
    const float *b = w + j * k_spatial;
    for (int si = 0; si < out_spatial; si++) {
      const float *a = dy + j + si * out_ch;
      int output_row = si / out_w;
      int output_col = si % out_w;
      int row_stride_offset = output_row * conv_param->stride_h_;
      int col_stride_offset = output_col * conv_param->stride_w_;
      for (int k = 0; k < k_spatial; k++) {
        int kernel_row = k / k_w;
        int kernel_col = k % k_w;
        int input_row = -conv_param->pad_u_ + kernel_row * conv_param->dilation_h_ + row_stride_offset;
        int input_col = -conv_param->pad_l_ + kernel_col * conv_param->dilation_w_ + col_stride_offset;
        if (((unsigned)(input_row) < (unsigned)(in_h)) && ((unsigned)(input_col) < (unsigned)(in_w))) {
          int offset = (input_row * in_w + input_col) * in_ch;
          c[offset] += a[0] * b[k];
        }
      }
    }
  }
  return NNACL_OK;
}
