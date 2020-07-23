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

#include "src/backend/arm/opclib/deconv.h"
void PackDeConvWeightFp32(const float *weight, float *dst, int input_channel, int output_channel, int plane) {
  /* ichwoc(nhwc)  ->  oc4 * h * w * incUP4 * 4 */
  int ic_up4 = UP_ROUND(input_channel, C4NUM);
  for (int oc = 0; oc < output_channel; oc++) {
    int oc4div = oc / C4NUM;
    int oc4mod = oc % C4NUM;
    for (int ic = 0; ic < input_channel; ic++) {
      for (int hw = 0; hw < plane; hw++) {
        int src_index = ic * plane * output_channel + hw * output_channel + oc;
        int dst_index = oc4div * ic_up4 * plane * C4NUM + hw * ic_up4 * C4NUM + ic * C4NUM + oc4mod;
        dst[dst_index] = weight[src_index];
      }
    }
  }
  return;
}

int DeConvFp32(const float *input, const float *weight, float *output, float *tmp_buffer,
               StrassenMatMulParameter matmul_param) {
  return StrassenMatmul(input, weight, output, &matmul_param, FP32_STRASSEN_MAX_RECURSION, 0, tmp_buffer);
}

int DeConvPostFp32(const float *src, float *dst, const float *bias, int oc4, int input_plane, int kernel_plane,
                   int output_plane, ConvParameter *conv_param) {
  for (int c = 0; c < oc4; c++) {
    float *dst_ptr = dst + c * output_plane * C4NUM;
    const float *src_ptr = src + c * input_plane * kernel_plane * C4NUM;
    memset(dst_ptr, 0, output_plane * C4NUM * sizeof(float));

    for (int ih = 0; ih < conv_param->input_h_; ih++) {
      for (int iw = 0; iw < conv_param->input_w_; iw++) {
        int oh = ih * conv_param->stride_h_ - conv_param->pad_h_;
        int ow = iw * conv_param->stride_w_ - conv_param->pad_w_;

        int kh_start = MSMAX(0, UP_DIV(-oh, conv_param->dilation_h_));
        int kh_end = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->output_h_ - oh, conv_param->dilation_h_));
        int kw_start = MSMAX(0, UP_DIV(-ow, conv_param->dilation_w_));
        int kw_end = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->output_w_ - ow, conv_param->dilation_w_));
        for (int kh = kh_start; kh < kh_end; kh++) {
          for (int kw = kw_start; kw < kw_end; kw++) {
            int src_index = ih * conv_param->input_w_ * C4NUM + iw * C4NUM +
                            kh * input_plane * conv_param->kernel_w_ * C4NUM + kw * input_plane * C4NUM;
            int dst_index = oh * conv_param->output_w_ * C4NUM + ow * C4NUM +
                            kh * conv_param->dilation_h_ * conv_param->output_w_ * C4NUM +
                            kw * conv_param->dilation_w_ * C4NUM;
            for (int i = 0; i < C4NUM; i++) {
              dst_ptr[dst_index + i] += src_ptr[src_index + i];
            }

          } /*kw*/
        }   /*kh*/
      }     /*iw*/
    }       /*ih*/
  }         /*oc4*/

  PostConvFuncFp32C4(dst, bias, oc4, output_plane, conv_param->is_relu_, conv_param->is_relu6_);
  return OPCLIB_OK;
}

int DeConvInt8(const int8_t *input, const int8_t *weight, int32_t *output, FullconnectionParameter *fc_param,
               ConvParameter *conv_param) {
  MatMulInt8(input, weight, output, fc_param->row_8_, fc_param->col_8_, fc_param->deep_,
             conv_param->conv_quant_arg_.quant_args_[0][0].zp_, conv_param->conv_quant_arg_.quant_args_[1][0].zp_);
  return OPCLIB_OK;
}

int DeConvPostInt8(const int32_t *src, const int32_t *bias, int32_t *tmp, int8_t *out, int oc8,
                   ConvParameter *conv_param) {
  size_t input_plane = conv_param->input_w_ * conv_param->input_h_;
  size_t kernel_plane = conv_param->kernel_w_ * conv_param->kernel_h_;
  size_t output_plane = conv_param->output_w_ * conv_param->output_h_;

  for (int c = 0; c < oc8; c++) {
    int32_t *dst_ptr = tmp + c * output_plane * C8NUM;
    const int32_t *src_ptr = src + c * input_plane * kernel_plane * C8NUM;
    memset(dst_ptr, 0, output_plane * C8NUM * sizeof(float));

    for (int ih = 0; ih < conv_param->input_h_; ih++) {
      for (int iw = 0; iw < conv_param->input_w_; iw++) {
        int oh = ih * conv_param->stride_h_ - conv_param->pad_h_;
        int ow = iw * conv_param->stride_w_ - conv_param->pad_w_;

        int kh_start = MSMAX(0, UP_DIV(-oh, conv_param->dilation_h_));
        int kh_end = MSMIN(conv_param->kernel_h_, UP_DIV(conv_param->output_h_ - oh, conv_param->dilation_h_));
        int kw_start = MSMAX(0, UP_DIV(-ow, conv_param->dilation_w_));
        int kw_end = MSMIN(conv_param->kernel_w_, UP_DIV(conv_param->output_w_ - ow, conv_param->dilation_w_));
        for (int kh = kh_start; kh < kh_end; kh++) {
          for (int kw = kw_start; kw < kw_end; kw++) {
            int src_index = ih * conv_param->input_w_ * C8NUM + iw * C8NUM +
                            kh * input_plane * conv_param->kernel_w_ * C8NUM + kw * input_plane * C8NUM;
            int dst_index = oh * conv_param->output_w_ * C8NUM + ow * C8NUM +
                            kh * conv_param->dilation_h_ * conv_param->output_w_ * C8NUM +
                            kw * conv_param->dilation_w_ * C8NUM;
            for (int i = 0; i < C8NUM; i++) {
              dst_ptr[dst_index + i] += src_ptr[src_index + i];
            }
          } /*kw*/
        }   /*kh*/
      }     /*iw*/
    }       /*ih*/
  }         /*oc8*/

  int8_t mini = (conv_param->is_relu_ || conv_param->is_relu6_) ? 0 : -128;
  int8_t maxi = (conv_param->is_relu6_) ? 6 : 127;
  PostFuncInt8(tmp, bias, out, conv_param->output_channel_, output_plane, UP_ROUND(conv_param->output_channel_, 8),
               UP_ROUND(output_plane, 8), conv_param->conv_quant_arg_.quant_args_[2][0].zp_,
               conv_param->conv_quant_arg_.real_multiplier_[0], mini, maxi);
  return OPCLIB_OK;
}