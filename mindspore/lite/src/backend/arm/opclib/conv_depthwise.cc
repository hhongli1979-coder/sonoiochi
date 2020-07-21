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

#include "src/backend/arm/opclib/conv_depthwise.h"
#ifdef ENABLE_ARM64
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/common_func.h"

void InitSlidingParam(SlidingWindowParam *sliding, const ConvParameter *conv_param) {
  int left = 0;
  int right = conv_param->output_w_;
  int top = 0;
  int bottom = conv_param->output_h_;

  for (; left * conv_param->stride_w_ < conv_param->pad_w_; left++) {
  }
  for (; (right - 1) * conv_param->stride_w_ - conv_param->pad_w_ + conv_param->kernel_w_ * conv_param->dilation_w_ >
           conv_param->input_w_ &&
         right > left;
       right--) {
  }
  for (; top * conv_param->stride_h_ < conv_param->pad_h_; top++) {
  }
  for (; (bottom - 1) * conv_param->stride_h_ - conv_param->pad_h_ + conv_param->kernel_h_ * conv_param->dilation_h_ >
           conv_param->input_h_ &&
         bottom > top;
       bottom--) {
  }
  sliding->left = left;
  sliding->right = right;
  sliding->top = top;
  sliding->bottom = bottom;
  sliding->OC4 = UP_DIV(conv_param->output_channel_, C4NUM);

  sliding->out_step = conv_param->output_h_ * conv_param->output_w_ * conv_param->output_channel_;
  sliding->out_step_c4 = conv_param->output_h_ * conv_param->output_w_ * C4NUM;
  sliding->out_h_step = conv_param->output_w_ * C4NUM;
  sliding->in_step = conv_param->input_h_ * conv_param->input_w_ * conv_param->input_channel_;
  sliding->in_step_c4 = conv_param->input_h_ * conv_param->input_w_ * C4NUM;
  sliding->in_h_step = conv_param->input_w_ * C4NUM;
  sliding->in_sh_step = conv_param->input_w_ * C4NUM * conv_param->stride_h_;    // stride H
  sliding->in_sw_step = C4NUM * conv_param->stride_h_;                           // stride W
  sliding->in_kh_step = conv_param->input_w_ * C4NUM * conv_param->dilation_h_;  // kernel H
  sliding->in_kw_step = C4NUM * conv_param->dilation_w_;                         // kernel W
  sliding->kernel_step = conv_param->kernel_w_ * conv_param->kernel_h_ * C4NUM;
}

void DepthwiseBorderPixel(float *dst, const float *src, const float *weight, int height, int width, int in_kh_step,
                          int in_kw_step, int kernel_w) {
  auto src_kh = src;
  auto weight_kh = weight;
  for (int kh = 0; kh < height; kh++) {
    auto src_kw = src_kh;
    auto weight_kw = weight_kh;
    for (int kw = 0; kw < width; kw++) {
#ifdef ENABLE_ARM64
      float32x4_t src_4 = vld1q_f32(src_kw);
      float32x4_t weight_4 = vld1q_f32(weight_kw);
      float32x4_t dst_4 = vld1q_f32(dst);
      dst_4 = vfmaq_f32(dst_4, src_4, weight_4);
      vst1q_f32(dst, dst_4);
#else
      for (int c = 0; c < C4NUM; c++) {
        dst[c] += src_kw[c] * weight_kw[c];
      }
#endif
      src_kw += in_kw_step;
      weight_kw += C4NUM;
    }  // kernel_w loop
    src_kh += in_kh_step;
    weight_kh += kernel_w * C4NUM;
  }  // kernel_h loop
}

void ComputeDepthwiseBorder(float *dst, const float *src, const float *weight, int top, int bottom, int left, int right,
                            const ConvParameter *conv_param, const SlidingWindowParam *sliding) {
  auto dst_h = dst + top * sliding->out_h_step;
  for (int oh = top; oh < bottom; oh++) {
    auto ih = oh * conv_param->stride_h_ - conv_param->pad_h_;
    int start_kh = MSMAX(0, UP_DIV(-ih, conv_param->dilation_h_));
    int end_kh = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->input_h_ - ih, conv_param->dilation_h_));
    auto src_h = src + ih * sliding->in_h_step;

    auto dst_kernel = dst_h + left * C4NUM;
    for (int ow = left; ow < right; ow++) {
      auto iw = ow * conv_param->stride_w_ - conv_param->pad_w_;
      int start_kw = MSMAX(0, UP_DIV(-iw, conv_param->dilation_w_));
      int end_kw = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->input_w_ - iw, conv_param->dilation_w_));
      auto src_w = src_h + iw * C4NUM;

      auto src_kernel = src_w + start_kh * sliding->in_kh_step + start_kw * sliding->in_kw_step;
      auto weight_kernel = weight + (start_kh * conv_param->kernel_w_ + start_kw) * C4NUM;

      DepthwiseBorderPixel(dst_kernel, src_kernel, weight_kernel, end_kh - start_kh, end_kw - start_kw,
                           sliding->in_kh_step, sliding->in_kw_step, conv_param->kernel_w_);

      dst_kernel += C4NUM;
    }  // width loop
    dst_h += sliding->out_h_step;
  }  // height loop
}

void ComputeDepthwiseCenter(float *dst, const float *src, const float *weight, int height, int width, int kernel_h,
                            int kernel_w, int out_h_step, int in_sh_step, int in_sw_step, int in_kh_step,
                            int in_kw_step) {
  auto dst_h = dst;
  auto src_h = src;
  for (int oh = 0; oh < height; oh++) {
    auto dst_w = dst_h;
    auto src_w = src_h;
    for (int ow = 0; ow < width; ow++) {
      auto src_kh = src_w;
      auto weight_kh = weight;
      for (int kh = 0; kh < kernel_h; kh++) {
        auto src_kw = src_kh;
        auto weight_kw = weight_kh;
        for (int kw = 0; kw < kernel_w; kw++) {
#ifdef ENABLE_ARM64
          float32x4_t src_4 = vld1q_f32(src_kw);
          float32x4_t weight_4 = vld1q_f32(weight_kw);
          float32x4_t dst_4 = vld1q_f32(dst_w);
          dst_4 = vfmaq_f32(dst_4, src_4, weight_4);
          vst1q_f32(dst_w, dst_4);
#else
          for (int c = 0; c < C4NUM; c++) {
            dst_w[c] += src_kw[c] * weight_kw[c];
          }
#endif
          src_kw += in_kw_step;
          weight_kw += C4NUM;
        }  // kernel_w loop
        src_kh += in_kh_step;
        weight_kh += kernel_w * C4NUM;
      }  // kernel_h loop
      dst_w += C4NUM;
      src_w += in_sw_step;
    }  // dst_width loop
    dst_h += out_h_step;
    src_h += in_sh_step;
  }  // dst_height loop
}

// conv depthwise fp32: sliding window
void ConvDwC4Fp32(float *output_data, const float *input_data, const float *weight_data, const float *bias_data,
                  const ConvParameter *conv_param, const SlidingWindowParam *sliding, int task_id) {
  auto src = input_data;
  auto dst = output_data;
  for (int b = 0; b < conv_param->output_batch_; b++) {
    for (int oc = task_id; oc < sliding->OC4; oc += conv_param->thread_num_) {
      auto src_data = src + oc * sliding->in_step_c4;
      auto dst_data = dst + oc * sliding->out_step_c4;
      auto weight = weight_data + oc * sliding->kernel_step;
      ComputeDepthwiseBorder(dst_data, src_data, weight, 0, sliding->top, 0, conv_param->output_w_, conv_param,
                             sliding);
      ComputeDepthwiseBorder(dst_data, src_data, weight, sliding->bottom, conv_param->output_h_, 0,
                             conv_param->output_w_, conv_param, sliding);
      ComputeDepthwiseBorder(dst_data, src_data, weight, sliding->top, sliding->bottom, 0, sliding->left, conv_param,
                             sliding);
      ComputeDepthwiseBorder(dst_data, src_data, weight, sliding->top, sliding->bottom, sliding->right,
                             conv_param->output_w_, conv_param, sliding);

      if (sliding->right > sliding->left && sliding->bottom > sliding->top) {
        int in_h_start = sliding->top * conv_param->stride_h_ - conv_param->pad_h_;
        int in_w_start = sliding->left * conv_param->stride_w_ - conv_param->pad_w_;
        auto in_t = src_data + in_h_start * sliding->in_h_step + in_w_start * C4NUM;
        auto out_t = dst_data + sliding->top * sliding->out_h_step + sliding->left * C4NUM;

        ComputeDepthwiseCenter(out_t, in_t, weight, sliding->bottom - sliding->top, sliding->right - sliding->left,
                               conv_param->kernel_h_, conv_param->kernel_w_, sliding->out_h_step, sliding->in_sh_step,
                               sliding->in_sw_step, sliding->in_kh_step, sliding->in_kw_step);
      }
    }  // output C4 loop
    // todo: check bias
    PostConvFuncFp32C4(dst, bias_data, sliding->OC4, conv_param->output_h_ * conv_param->output_w_,
                       conv_param->is_relu_, conv_param->is_relu6_);
    src += sliding->in_step;
    dst += sliding->out_step;
  }  // batch loop
  // output nc4hwc4
}

void DeconvDepthwiseBorderPixel(float *dst, const float *src, const float *weight, int height, int width,
                                int in_kh_step, int in_kw_step, int kernel_w) {
  auto dst_kh = dst;
  auto weight_kh = weight;
  for (int kh = 0; kh < height; kh++) {
    auto dst_kw = dst_kh;
    auto weight_kw = weight_kh;
    for (int kw = 0; kw < width; kw++) {
#ifdef ENABLE_ARM64
      float32x4_t src_4 = vld1q_f32(src);
      float32x4_t weight_4 = vld1q_f32(weight_kw);
      float32x4_t dst_4 = vld1q_f32(dst_kw);
      dst_4 = vfmaq_f32(dst_4, src_4, weight_4);
      vst1q_f32(dst_kw, dst_4);
#else
      for (int c = 0; c < C4NUM; c++) {
        dst_kw[c] += src[c] * weight_kw[c];
      }
#endif
      dst_kw += in_kw_step;
      weight_kw += C4NUM;
    }  // kernel_w loop
    dst_kh += in_kh_step;
    weight_kh += kernel_w * C4NUM;
  }  // kernel_h loop
}

void ComputeDeconvDepthwiseBorder(float *dst, const float *src, const float *weight, int top, int bottom, int left,
                                  int right, const ConvParameter *conv_param, const SlidingWindowParam *sliding) {
  auto src_h = src + top * sliding->out_h_step;
  for (int ih = top; ih < bottom; ih++) {
    auto oh = ih * conv_param->stride_h_ - conv_param->pad_h_;
    int start_kh = MSMAX(0, UP_DIV(-oh, conv_param->dilation_h_));
    int end_kh = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->output_h_ - oh, conv_param->dilation_h_));
    auto dst_h = dst + oh * sliding->in_h_step;

    auto src_kernel = src_h + left * C4NUM;
    for (int iw = left; iw < right; iw++) {
      auto ow = iw * conv_param->stride_w_ - conv_param->pad_w_;
      int start_kw = MSMAX(0, UP_DIV(-ow, conv_param->dilation_w_));
      int end_kw = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->output_w_ - ow, conv_param->dilation_w_));
      auto dst_w = dst_h + ow * C4NUM;

      auto weight_kernel = weight + (start_kh * conv_param->kernel_w_ + start_kw) * C4NUM;
      auto dst_kernel = dst_w + start_kh * sliding->in_kh_step + start_kw * sliding->in_kw_step;

      DeconvDepthwiseBorderPixel(dst_kernel, src_kernel, weight_kernel, end_kh - start_kh, end_kw - start_kw,
                                 sliding->in_kh_step, sliding->in_kw_step, conv_param->kernel_w_);
      src_kernel += C4NUM;
    }  // width loop
    src_h += sliding->out_h_step;
  }  // height loop
}

void ComputeDeconvDepthwiseCenter(float *dst, const float *src, const float *weight, int height, int width,
                                  int kernel_h, int kernel_w, int out_h_step, int in_sh_step, int in_sw_step,
                                  int in_kh_step, int in_kw_step) {
  auto dst_h = dst;
  auto src_h = src;
  for (int oh = 0; oh < height; oh++) {
    auto dst_w = dst_h;
    auto src_w = src_h;
    for (int ow = 0; ow < width; ow++) {
      auto dst_kh = dst_w;
      auto weight_kh = weight;
      for (int kh = 0; kh < kernel_h; kh++) {
        auto dst_kw = dst_kh;
        auto weight_kw = weight_kh;
        for (int kw = 0; kw < kernel_w; kw++) {
#ifdef ENABLE_ARM64
          float32x4_t src_4 = vld1q_f32(src_w);
          float32x4_t weight_4 = vld1q_f32(weight_kw);
          float32x4_t dst_4 = vld1q_f32(dst_kw);
          dst_4 = vfmaq_f32(dst_4, src_4, weight_4);
          vst1q_f32(dst_kw, dst_4);
#else
          for (int c = 0; c < C4NUM; c++) {
            dst_kw[c] += src_w[c] * weight_kw[c];
          }
#endif
          dst_kw += in_kw_step;
          weight_kw += C4NUM;
        }  // kernel_w loop
        dst_kh += in_kh_step;
        weight_kh += kernel_w * C4NUM;
      }  // kernel_h loop
      dst_w += in_sw_step;
      src_w += C4NUM;
    }  // dst_width loop
    dst_h += in_sh_step;
    src_h += out_h_step;
  }  // dst_height loop
}

// deconv depthwise fp32: sliding window
void DeconvDwC4Fp32(float *output_data, const float *input_data, const float *weight_data, const float *bias_data,
                    const ConvParameter *conv_param, const SlidingWindowParam *sliding, int task_id) {
  auto src = input_data;
  auto dst = output_data;
  for (int b = 0; b < conv_param->output_batch_; b++) {
    for (int oc = task_id; oc < sliding->OC4; oc += conv_param->thread_num_) {
      auto src_data = src + oc * sliding->out_step_c4;
      auto dst_data = dst + oc * sliding->in_step_c4;
      auto weight = weight_data + oc * sliding->kernel_step;
      ComputeDeconvDepthwiseBorder(dst_data, src_data, weight, 0, sliding->top, 0, conv_param->input_w_, conv_param,
                                   sliding);
      ComputeDeconvDepthwiseBorder(dst_data, src_data, weight, sliding->bottom, conv_param->input_h_, 0,
                                   conv_param->input_w_, conv_param, sliding);
      ComputeDeconvDepthwiseBorder(dst_data, src_data, weight, sliding->top, sliding->bottom, 0, sliding->left,
                                   conv_param, sliding);
      ComputeDeconvDepthwiseBorder(dst_data, src_data, weight, sliding->top, sliding->bottom, sliding->right,
                                   conv_param->input_w_, conv_param, sliding);

      if (sliding->right > sliding->left && sliding->bottom > sliding->top) {
        int oh_h_start = sliding->top * conv_param->stride_h_ - conv_param->pad_h_;
        int oh_w_start = sliding->left * conv_param->stride_w_ - conv_param->pad_w_;
        auto out_t = dst_data + oh_h_start * sliding->in_h_step + oh_w_start * C4NUM;
        auto in_t = src_data + sliding->top * sliding->out_h_step + sliding->left * C4NUM;

        ComputeDeconvDepthwiseCenter(out_t, in_t, weight, sliding->bottom - sliding->top,
                                     sliding->right - sliding->left, conv_param->kernel_h_, conv_param->kernel_w_,
                                     sliding->out_h_step, sliding->in_sh_step, sliding->in_sw_step, sliding->in_kh_step,
                                     sliding->in_kw_step);
      }
    }  // output C4 loop
    // todo: check bias
    PostConvFuncFp32C4(dst, bias_data, sliding->OC4, conv_param->output_h_ * conv_param->output_w_,
                       conv_param->is_relu_, conv_param->is_relu6_);
    src += sliding->in_step;
    dst += sliding->out_step;
  }  // batch loop
  // output nc4hwc4
}
