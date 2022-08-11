/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "nnacl/fp32/conv_sw_avx512_fp32.h"
#include "nnacl/intrinsics/ms_simd_avx_instructions.h"

typedef void (*SWConvAVX512Kernel)(float *dst, const float *src, const float *weight, const float *bias,
                                   size_t kernel_h, size_t kernel_w, size_t act_flag, size_t ow_block, size_t oc_block,
                                   size_t oc_algin, size_t ic_algin, size_t in_kw_step, size_t in_kh_step,
                                   size_t in_sw_step, size_t kw_remainder, size_t write_mode);
#define BLOCK_NUM 16

void SWConvWxKAVX512AVXKernel(float *dst, const float *src, const float *weight, const float *bias, size_t kernel_h,
                              size_t kernel_w, size_t act_flag, size_t ow_block, size_t oc_block, size_t out_step,
                              size_t ic_algin, size_t in_kw_step, size_t in_kh_step, size_t in_sw_step,
                              size_t kw_remainder, size_t write_mode) {
  __m512 dst_data[24];
  const float *src_kh[12];
  const float *src_kw[12];
  __m512 weight_data[6];
  for (int i = 0; i < ow_block; ++i) {
    if (bias != NULL) {
      for (int j = 0; j < oc_block; ++j) {
        dst_data[i * oc_block + j] = _mm512_loadu_ps(bias + j * BLOCK_NUM);
      }
    } else {
      for (int j = 0; j < oc_block; ++j) {
        dst_data[i * oc_block + j] = _mm512_set1_ps(0.0f);
      }
    }
    src_kh[i] = src + i * in_sw_step;
    src_kw[i] = NULL;
  }

  const float *weight_kernel = weight;
  for (int kh = 0; kh < kernel_h; kh++) {
    for (int i = 0; i < ow_block; ++i) {
      src_kw[i] = src_kh[i];
    }
    for (int kw = 0; kw < kernel_w; kw++) {
      for (int ic = 0; ic < ic_algin; ++ic) {
        for (int j = 0; j < oc_block; ++j) {
          weight_data[j] = _mm512_loadu_ps(weight_kernel + j * BLOCK_NUM);
        }
        for (int i = 0; i < ow_block; ++i) {
          for (int j = 0; j < oc_block; ++j) {
            dst_data[i * oc_block + j] += src_kw[i][ic] * weight_data[j];
          }
        }
        weight_kernel += BLOCK_NUM * oc_block;
      }  // ic loop
      for (int i = 0; i < ow_block; ++i) {
        src_kw[i] += in_kw_step;
      }
    }  // kernel_w loop
    weight_kernel += kw_remainder;
    for (int i = 0; i < ow_block; ++i) {
      src_kh[i] += in_kh_step;
    }
  }  // kernel_h loop
  // add bias and relu
  for (int i = 0; i < ow_block; ++i) {
    for (int j = 0; j < oc_block; ++j) {
      if (0x1 & act_flag) {  // relu6
        dst_data[i * oc_block + j] = _mm512_min_ps(dst_data[i * oc_block + j], _mm512_set1_ps(6.0f));
      }
      if (0x2 & act_flag) {  // relu
        dst_data[i * oc_block + j] = _mm512_max_ps(dst_data[i * oc_block + j], _mm512_set1_ps(0.0f));
      }
      if (write_mode == C13NUM) {
        // write nc8hw8
        _mm512_storeu_ps(dst + j * out_step + i * BLOCK_NUM, dst_data[i * oc_block + j]);
      } else {
        // write nhwc
        _mm512_storeu_ps(dst + i * out_step + j * BLOCK_NUM, dst_data[i * oc_block + j]);
      }
    }
  }
}

void SWAVX512Border(float *dst, const float *src, const float *weight, const float *bias, int top, int bottom, int left,
                    int right, const ConvParameter *conv_param, const SlidingWindowParam *sw_param,
                    const SWConvAVX512Kernel kernel, int act_type, int ow_bock, int oc_block, size_t write_mode) {
  for (int oh = top; oh < bottom; oh++) {  // now h is only loop one time
    int ih = oh * conv_param->stride_h_ - conv_param->pad_u_;
    int start_kh = MSMAX(0, UP_DIV(-ih, conv_param->dilation_h_));
    int end_kh = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->input_h_ - ih, conv_param->dilation_h_));
    const float *src_h = src + ih * sw_param->in_h_step_;
    float *dst_kernel = dst + left * sw_param->out_w_step_;
    for (int ow = left; ow < right; ow += ow_bock) {
      int iw = ow * conv_param->stride_w_ - conv_param->pad_l_;
      int start_kw = MSMAX(0, UP_DIV(-iw, conv_param->dilation_w_));
      int end_kw = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->input_w_ - iw, conv_param->dilation_w_));
      const float *src_w = src_h + iw * sw_param->ic_align_;
      const float *src_kernel = src_w + start_kh * sw_param->in_kh_step_ + start_kw * sw_param->in_kw_step_;
      const float *weight_kernel =
        weight + (start_kh * conv_param->kernel_w_ + start_kw) * sw_param->ic_align_ * BLOCK_NUM * oc_block;
      kernel(dst_kernel, src_kernel, weight_kernel, bias, end_kh - start_kh, end_kw - start_kw, act_type, ow_bock,
             oc_block, sw_param->out_block_step_, sw_param->ic_align_, sw_param->in_kw_step_, sw_param->in_kh_step_,
             sw_param->in_sw_step_,
             (conv_param->kernel_w_ - end_kw + start_kw) * BLOCK_NUM * oc_block * sw_param->ic_align_, write_mode);
      dst_kernel += ow_bock * sw_param->out_w_step_;
    }  // width loop
    dst += sw_param->out_h_step_;
  }  // height loop
}

// fp32 sliding window common conv
void ConvSWAVX512Fp32(const float *input_data, const float *packed_weight, const float *bias_data, float *output_data,
                      int task_id, ConvParameter *conv_param, SlidingWindowParam *sw_param) {
  int out_h = conv_param->output_h_;
  int oh_step = UP_DIV(out_h, conv_param->thread_num_);
  int oh_start = oh_step * task_id;
  int oh_end = MSMIN(oh_start + oh_step, out_h);
  if (oh_start >= oh_end) {
    return;
  }
  int oc_tile_ = BLOCK_NUM;  // oc in algin to BLOCK_NUM in x86_64_avx
  int act_type = 0;
  if (conv_param->act_type_ == ActType_Relu6) {
    act_type += 1;
  }
  if (conv_param->act_type_ == ActType_Relu || conv_param->act_type_ == ActType_Relu6) {
    act_type += C2NUM;
  }
  int kernel_h = conv_param->kernel_h_;
  int kernel_w = conv_param->kernel_w_;
  int ic_algin = sw_param->ic_align_;
  int in_sw_step = sw_param->in_sw_step_;
  int in_kw_step = sw_param->in_kw_step_;
  int in_kh_step = sw_param->in_kh_step_;
  int in_sh_step = sw_param->in_sh_step_;
  int out_h_step = sw_param->out_h_step_;
  int out_c_step = sw_param->out_c_step_;
  int out_w_step = sw_param->out_w_step_;
  int out_block_step = sw_param->out_block_step_;
  int kernel_step = sw_param->kernel_step_;
  int in_step = sw_param->in_step_;
  int out_step = sw_param->out_step_;
  int c_block = sw_param->c_block_;
  int top = sw_param->top_;
  int left = sw_param->left_;
  int right = sw_param->right_;
  int bottom = sw_param->bottom_;
  int stride_h = conv_param->stride_h_;
  int stride_w = conv_param->stride_w_;
  int out_w = conv_param->output_w_;
  int pad_u = conv_param->pad_u_;
  int pad_l = conv_param->pad_l_;
  int in_h_step = sw_param->in_h_step_;
  int out_batch = conv_param->output_batch_;
  int in_h_start = top * stride_h - pad_u;
  int in_w_start = left * stride_w - pad_l;
  int center_step = in_h_start * in_h_step + in_w_start * ic_algin;
  int write_mode = conv_param->out_format_;
  const int ow_block_num[4] = {C12NUM, C12NUM, C8NUM, C6NUM};

  SWConvAVX512Kernel kernel[C4NUM][C13NUM];

  // #ifdef ENABLE_DEBUG
  for (int i = 0; i < C4NUM; i++) {
    for (int j = 0; j < C13NUM; j++) {
      kernel[i][j] = SWConvWxKAVX512AVXKernel;
    }
  }

  for (int b = 0; b < out_batch; b++) {
    for (int oh = oh_start; oh < oh_end; oh += 1) {
      float *dst_oh = output_data + oh * out_h_step;
      const float *src_h = input_data + center_step;

      int oc_block = 0;
      const float *bias = bias_data;
      for (int oc = 0; oc < c_block; oc += oc_block) {
        oc_block = MSMIN(C4NUM, c_block - oc);  // 4 3 2 1
        const float *weight = packed_weight + oc * kernel_step;
        if (bias != NULL) {
          bias = bias_data + oc * oc_tile_;
        }
        // nhwc dst_w = dst_oh + oc * oc_tile_;  nc8hw8 dst_w = dst_oh * oc * ow * oh * oc_tile_;
        float *dst_oc = dst_oh + oc * out_c_step;
        const SWConvAVX512Kernel kernel_border = kernel[oc_block - 1][1];
        if (oh < top || oh >= bottom) {  // oh in up or down border
          SWAVX512Border(dst_oc, input_data, weight, bias, oh, oh + 1, 0, out_w, conv_param, sw_param, kernel_border,
                         act_type, 1, oc_block, write_mode);
        } else {  // oh in center
          // ow in right
          SWAVX512Border(dst_oc, input_data, weight, bias, oh, oh + 1, 0, left, conv_param, sw_param, kernel_border,
                         act_type, 1, oc_block, write_mode);
          // ow in center
          const float *src_w = src_h + (oh - top) * in_sh_step;
          int ow_block = ow_block_num[oc_block - 1];         // 12 6 4 3
          for (int ow = left; ow < right; ow += ow_block) {  // left ~ right
            ow_block = MSMIN(ow_block, right - ow);
            kernel[oc_block - 1][ow_block](dst_oc + ow * out_w_step, src_w, weight, bias, kernel_h, kernel_w, act_type,
                                           ow_block, oc_block, out_block_step, ic_algin, in_kw_step, in_kh_step,
                                           in_sw_step, 0, write_mode);
            src_w += ow_block * in_sw_step;
          }
          // ow in left
          SWAVX512Border(dst_oc, input_data, weight, bias, oh, oh + 1, right, out_w, conv_param, sw_param,
                         kernel_border, act_type, 1, oc_block, write_mode);
        }
      }
    }  // output h loop
    input_data += in_step;
    output_data += out_step;
  }  // batch loop
}
