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
#include "src/backend/arm/opclib/op_comm.h"

void DwConv(float *input_data, float *weight_data, float *bias_data, float *output_data,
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

//void InitBorder(ConvParameter *param, Border *border) {
//  border->left = MSVALID(0, UP_DIV(param->pad_w_, param->stride_w_), param->output_w_);
//  border->right =
//    MSVALID(border->left,
//            DOWN_DIV((param->input_w_ + param->pad_w_ - param->kernel_w_ * param->dilation_w_), param->stride_w_) + 1,
//            param->output_w_);
//
//  border->top = MSVALID(0, ceil(param->pad_h_ / param->stride_h_), param->output_h_);
//  border->bottom =
//    MSVALID(border->top,
//            floor((param->input_h_ + param->pad_h_ - param->kernel_h_ * param->dilation_h_) / param->stride_h_) + 1,
//            param->output_h_);
//}
//
//void ComputeBorder(float *dst, const float *src, const float *weight, int l, int r, int t, int b) {
//  for (int oh = t; oh < b; oh ++) {
//    for (int ow = l; ow < r; ow++) {
//
//    }
//  }
//}
//
//// optimized: sliding window
//void DwConvTmp(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
//               ConvParameter *conv_param) {
//  Border *border;
//  InitBorder(conv_param, border);
//
//  for (int b = 0; b < conv_param->output_batch_; b++) {
//    // todo
//    for (int c = 0; c < conv_param->output_channel_; c++) {
//      const float *src = input_data + c * conv_param->input_w_ * conv_param->input_h_;
//      const float *weight = weight_data + c * conv_param->kernel_w_ * conv_param->kernel_h_;
//      const float *bias = bias_data + c;
//      float *dst = output_data + c * conv_param->output_w_ * conv_param->output_h_;
//
//      ComputeBorder(dst, src, weight, 0, conv_param->output_w_, 0, border->top);
//      ComputeBorder(dst, src, weight, 0, conv_param->output_w_, border->bottom, conv_param->output_h_);
//      ComputeBorder(dst, src, weight, 0, border->left, border->top, border->bottom);
//      ComputeBorder(dst, src, weight, border->right, conv_param->output_w_, border->top, border->bottom);
//
//      if (border->right > border->left && border->bottom > border->top) {
//
//      }
//    }
//  }
//}
