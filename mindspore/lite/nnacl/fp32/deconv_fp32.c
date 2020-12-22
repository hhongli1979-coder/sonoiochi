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

#include "nnacl/fp32/deconv_fp32.h"
void DeconvMerge(const float *src, float *out, size_t ihw_start, size_t ihw_end, ConvParameter *conv_param) {
  size_t kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;
  size_t src_iw_stride = kernel_plane * conv_param->output_channel_;
  size_t src_ih_stride = conv_param->input_w_ * kernel_plane * conv_param->output_channel_;
  size_t src_kw_stride = conv_param->output_channel_;
  size_t src_kh_stride = conv_param->kernel_w_ * conv_param->output_channel_;
  size_t dst_ow_stride = conv_param->output_channel_;
  size_t dst_oh_stride = conv_param->output_w_ * conv_param->output_channel_;
  size_t dst_kh_stride = conv_param->dilation_h_ * conv_param->output_w_ * conv_param->output_channel_;
  size_t dst_kw_stride = conv_param->dilation_w_ * conv_param->output_channel_;

  for (size_t ihw = ihw_start; ihw < ihw_end; ihw++) {
    int ih = ihw / conv_param->input_w_;
    int iw = ihw - ih * conv_param->input_w_;
    int oh = ih * conv_param->stride_h_ - conv_param->pad_u_;
    int ow = iw * conv_param->stride_w_ - conv_param->pad_l_;
    int kh_start = MSMAX(0, UP_DIV(-oh, conv_param->dilation_h_));
    int kh_end = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->output_h_ - oh, conv_param->dilation_h_));
    int kw_start = MSMAX(0, UP_DIV(-ow, conv_param->dilation_w_));
    int kw_end = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->output_w_ - ow, conv_param->dilation_w_));
    for (size_t kh = kh_start; kh < kh_end; kh++) {
      for (size_t kw = kw_start; kw < kw_end; kw++) {
        int src_index = ih * src_ih_stride + iw * src_iw_stride + kh * src_kh_stride + kw * src_kw_stride;
        int dst_index = oh * dst_oh_stride + ow * dst_ow_stride + kh * dst_kh_stride + kw * dst_kw_stride;
        const float *tmp_src = src + src_index;
        float *tmp_dst = out + dst_index;
        int oc_index = 0;
#ifdef ENABLE_ARM
        for (; oc_index < conv_param->output_channel_ - 8; oc_index += 8) {
          float32x4_t srcv1 = vld1q_f32(tmp_src + oc_index);
          float32x4_t srcv2 = vld1q_f32(tmp_src + oc_index + 4);
          float32x4_t dstv1 = vld1q_f32(tmp_dst + oc_index);
          float32x4_t dstv2 = vld1q_f32(tmp_dst + oc_index + 4);
          dstv1 = vaddq_f32(srcv1, dstv1);
          dstv2 = vaddq_f32(srcv2, dstv2);
          vst1q_f32(tmp_dst + oc_index, dstv1);
          vst1q_f32(tmp_dst + oc_index + 4, dstv2);
        }
#endif
        for (; oc_index < conv_param->output_channel_; oc_index++) {
          tmp_dst[oc_index] += tmp_src[oc_index];
        }
      } /*kw*/
    }   /*kh*/
  }     /*ihw*/
  return;
}
