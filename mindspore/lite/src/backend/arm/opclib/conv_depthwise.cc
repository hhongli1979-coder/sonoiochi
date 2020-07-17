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
#include <string.h>
#include "src/backend/arm/opclib/op_base.h"
#include "src/backend/arm/opclib/pack.h"
#include "src/backend/arm/opclib/common_func.h"

void DwConv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
            ConvParameter *conv_param) {
  // only implement by c
  for (int b = 0; b < conv_param->output_batch_; b++) {
    for (int oh = 0; oh < conv_param->output_h_; oh++) {
      for (int ow = 0; ow < conv_param->output_w_; ow++) {
        for (int c = 0; c < conv_param->output_channel_; c++) {
          auto dst_offest = b * conv_param->output_h_ * conv_param->output_w_ * conv_param->output_channel_ +
                            oh * conv_param->output_w_ * conv_param->output_channel_ +
                            ow * conv_param->output_channel_ + c;
          for (int kh = 0; kh < conv_param->kernel_h_; kh++) {
            auto ih = oh * conv_param->stride_h_ + kh * conv_param->dilation_h_ - conv_param->pad_h_;
            if (ih >= 0 && ih < conv_param->input_h_) {
              for (int kw = 0; kw < conv_param->kernel_w_; kw++) {
                auto iw = ow * conv_param->stride_w_ + kw * conv_param->dilation_w_ - conv_param->pad_w_;
                if (iw >= 0 && iw < conv_param->input_w_) {
                  auto src_offest = b * conv_param->input_h_ * conv_param->input_w_ * conv_param->input_channel_ +
                                    ih * conv_param->input_w_ * conv_param->input_channel_ +
                                    iw * conv_param->input_channel_ + c;
                  auto weight_offest = kh * conv_param->kernel_w_ * conv_param->output_channel_ +
                                       kw * conv_param->output_channel_ + c;  // ic = gruop
                  //                  auto weight_offest =
                  //                    c * conv_param->kernel_h_ * conv_param->kernel_w_ + kh * conv_param->kernel_w_ +
                  //                    kw; // oc = group
                  output_data[dst_offest] += input_data[src_offest] * weight_data[weight_offest];
                }
              }
            }
          }
          output_data[dst_offest] += bias_data[c];
        }
      }
    }
  }
}

void DepthwiseBorderPixel(float *dst, const float *src, const float *weight, int height, int width, int in_kh_step,
                          int in_kw_step, int kernel_w) {
  for (int kh = 0; kh < height; kh++) {
    auto src_kh = src + kh * in_kh_step;
    auto weight_kh = weight + kh * kernel_w * C4NUM;
    for (int kw = 0; kw < width; kw++) {
      auto src_kw = src_kh + kw * in_kw_step;
      auto weight_kw = weight_kh + kw * C4NUM;

      for (int c = 0; c < C4NUM; c++) {
        dst[c] += src_kw[c] * weight_kw[c];
      }
    }
  }
}

void ComputeDepthwiseBorder(float *dst, const float *src, const float *weight, int top, int bottom, int left, int right,
                            ConvParameter *conv_param) {
  int out_h_step = conv_param->output_w_ * C4NUM;
  int in_h_step = conv_param->input_w_ * C4NUM;
  int in_kh_step = conv_param->input_w_ * C4NUM * conv_param->dilation_h_;  // kernel H
  int in_kw_step = C4NUM * conv_param->dilation_w_;                         // kernel W

  for (int oh = top; oh < bottom; oh++) {
    auto dst_h = dst + oh * out_h_step;
    auto ih = oh * conv_param->stride_h_ - conv_param->pad_h_;
    int start_kh = MSMAX(0, UP_DIV(-ih, conv_param->dilation_h_));
    int end_kh = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->input_h_ - ih, conv_param->dilation_h_));
    auto src_h = src + ih * conv_param->input_w_ * C4NUM;

    for (int ow = left; ow < right; ow++) {
      auto dst_kernel = dst_h + ow * C4NUM;
      auto iw = ow * conv_param->stride_w_ - conv_param->pad_w_;
      int start_kw = MSMAX(0, UP_DIV(-iw, conv_param->dilation_w_));
      int end_kw = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->input_w_ - iw, conv_param->dilation_w_));
      auto src_w = src_h + iw * C4NUM;

      auto src_kernel =
        src_w +
        (start_kh * conv_param->input_w_ * conv_param->dilation_h_ + start_kw * conv_param->dilation_w_) * C4NUM;
      auto weight_kernel = weight + (start_kh * conv_param->kernel_w_ + start_kw) * C4NUM;

      DepthwiseBorderPixel(dst_kernel, src_kernel, weight_kernel, end_kh - start_kh, end_kw - start_kw, in_kh_step,
                           in_kw_step, conv_param->kernel_w_);
    }
  }
}

void ComputeDepthwiseCenter(float *dst, const float *src, const float *weight, int height, int width, int kernel_h,
                            int kernel_w, int out_h_step, int in_sh_step, int in_sw_step, int in_kh_step,
                            int in_kw_step) {
  for (int oh = 0; oh < height; oh++) {
    auto dst_h = dst + oh * out_h_step;
    auto src_h = src + oh * in_sh_step;
    for (int ow = 0; ow < width; ow++) {
      auto dst_w = dst_h + ow * C4NUM;
      auto src_w = src_h + ow * in_sw_step;

      for (int kh = 0; kh < kernel_h; kh++) {
        auto src_kh = src_w + kh * in_kh_step;
        auto weight_kh = weight + kh * kernel_w * C4NUM;
        for (int kw = 0; kw < kernel_w; kw++) {
          auto src_kw = src_kh + kw * in_kw_step;
          auto weight_kw = weight_kh + kw * C4NUM;

          for (int c = 0; c < C4NUM; c++) {
            dst_w[c] += src_kw[c] * weight_kw[c];
          }
        }
      }
    }
  }
}

// conv depthwise fp32: sliding window
void DwConvC4(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
              ConvParameter *conv_param) {
  int in_batch = conv_param->input_batch_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int in_channel = conv_param->input_channel_;
  int out_batch = conv_param->output_batch_;
  int out_h = conv_param->output_h_;
  int out_w = conv_param->output_w_;
  int out_channel = conv_param->output_channel_;
  int OC4 = UP_DIV(out_channel, C4NUM);

  // compute border value
  int left = MSVALID(0, UP_DIV(conv_param->pad_w_, conv_param->stride_w_), conv_param->output_w_);
  int right =
    MSVALID(left,
            DOWN_DIV((conv_param->input_w_ + conv_param->pad_w_ - conv_param->kernel_w_ * conv_param->dilation_w_),
                     conv_param->stride_w_) +
              1,
            conv_param->output_w_);

  int top = MSVALID(0, UP_DIV(conv_param->pad_h_, conv_param->stride_h_), conv_param->output_h_);
  int bottom =
    MSVALID(top,
            DOWN_DIV((conv_param->input_h_ + conv_param->pad_h_ - conv_param->kernel_h_ * conv_param->dilation_h_),
                     conv_param->stride_h_) +
              1,
            conv_param->output_h_);

  int out_step = out_h * out_w * C4NUM;
  int out_h_step = out_w * C4NUM;
  int in_step = in_h * in_w * C4NUM;
  int in_h_step = in_w * C4NUM;
  int in_sh_step = in_w * C4NUM * conv_param->stride_h_;    // stride H
  int in_sw_step = C4NUM * conv_param->stride_h_;           // stride W
  int in_kh_step = in_w * C4NUM * conv_param->dilation_h_;  // kernel H
  int in_kw_step = C4NUM * conv_param->dilation_w_;         // kernel W

  for (int b = 0; b < out_batch; b++) {
    const float *in = input_data + b * in_h * in_w * in_channel;
    float *out = output_data + b * out_h * out_w * out_channel;

    for (int oc = 0; oc < OC4; oc++) {
      const float *in_data = in + oc * in_step;
      auto out_data = out + oc * out_step;
      const float *weight = weight_data + oc * conv_param->kernel_w_ * conv_param->kernel_h_ * C4NUM;
      const float *bias = bias_data + oc * C4NUM;

      ComputeDepthwiseBorder(out_data, in_data, weight, 0, top, 0, out_w, conv_param);
      ComputeDepthwiseBorder(out_data, in_data, weight, bottom, out_h, 0, out_w, conv_param);
      ComputeDepthwiseBorder(out_data, in_data, weight, top, bottom, 0, left, conv_param);
      ComputeDepthwiseBorder(out_data, in_data, weight, top, bottom, right, out_w, conv_param);

      if (right > left && bottom > top) {
        int in_h_start = top * conv_param->stride_h_ - conv_param->pad_h_;
        int in_w_start = left * conv_param->stride_w_ - conv_param->pad_w_;
        auto in_t = in_data + in_h_start * in_h_step + in_w_start * C4NUM;
        auto out_t = out_data + top * out_h_step + left * C4NUM;

        ComputeDepthwiseCenter(out_t, in_t, weight, bottom - top, right - left, conv_param->kernel_h_,
                               conv_param->kernel_w_, out_h_step, in_sh_step, in_sw_step, in_kh_step, in_kw_step);
      }
    }
    // todo check
    PostConvFuncFp32C4(out, bias_data, OC4, out_h * out_w, conv_param->is_relu_, conv_param->is_relu6_);
  }
  // output nc4hwc4
}
