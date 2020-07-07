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

#include "src/backend/arm/opclib/common_func.h"

#ifndef __aarch64__
void MatrixAdd(const float *a_ptr, const float *b_ptr, float *dst, size_t a_stride, size_t b_stride, size_t c_stride,
               size_t row, size_t col) {
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      int a_index = r * a_stride + c;
      int b_index = r * b_stride + c;
      int c_index = r * c_stride + c;
      dst[c_index] = a_ptr[a_index] + b_ptr[b_index];
    }
  }
  return;
}

void IndirectGemmFp32_8x8(float *output, const float *input, const float *weight, const float *bias, size_t step,
                          size_t ic4, size_t output_channel, size_t offset, size_t mode, size_t writeC4, size_t relu,
                          size_t relu6) {
  int tile_num = 8;
  if (mode && writeC4) {
    for (int i = 0; i < tile_num; i++) {
      int input_tile_offset = i * C4NUM;
      int output_tile_offset = i * output_channel * 16;
      for (int j = 0; j < output_channel; j++) {
        int oc4_block = j / 4;
        int oc4_res = j % 4;
        int oc8_block = oc4_block / 2;
        int oc8_res = oc4_block % 2;
        int weight_oc_offset = oc8_block * 16 * ic4 * C4NUM * 8 + oc8_res * 4 + oc4_res;
        // todo nc4hw4 -> nhwc
        int out_oc_offset = output_tile_offset + oc4_block * 16 * C4NUM + oc4_res;

        for (int n = 0; n < step; n++) {
          int input_kw_offset = input_tile_offset + n * ic4 * C4NUM * tile_num;
          int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * 8;
          int output_kw_offset = out_oc_offset + n * C4NUM;
          float acc = 0;

          for (int k = 0; k < ic4; k++) {
            int input_ic4_offset = input_kw_offset + k * tile_num * C4NUM;
            int weight_ic4_offset = weight_kw_offset + k * C4NUM * 8;
            for (int m = 0; m < 4; m++) {
              int input_ic_offset = input_ic4_offset + m;
              int weight_ic_offset = weight_ic4_offset + m * 8;
              acc += (weight + weight_ic_offset)[0] * (input + input_ic_offset)[0];
            }
          }

          (output + output_kw_offset)[0] = acc;
        }
      }
    }
  } else if (mode) {
    for (int r = 0; r < 8; r++) {
      for (int c = 0; c < output_channel; c++) {
        float value = 0;
        for (int deep = 0; deep < ic4; deep++) {
          int d4mod = deep % 4;
          int d4div = deep / 4;
          int a_index = d4div * 4 * 8 + r * 4 + d4mod;
          int b_index = 8 * deep + c;
          value += input[a_index] * weight[b_index];
        }
        output[r * offset + c] = value;
      }
    }
  }
}
#endif

void PostConvFunc(float *output_ptr, const float *bias_ptr, ConvParameter *conv_param) {
  bool relu = (conv_param->act_type_ == ACTIVATION_RELU);
  bool relu6 = (conv_param->act_type_ == ACTIVATION_RELU6);
  for (int hw = 0; hw < (conv_param->output_h_ * conv_param->output_w_); hw++) {
    for (int oc = 0; oc < conv_param->output_channel_; oc++) {
      int index = hw * conv_param->output_channel_ + oc;
      output_ptr[index] = output_ptr[index] + bias_ptr[oc];
      output_ptr[index] = (relu) ? (MSMAX(0, output_ptr[index])) : (output_ptr[index]);
      output_ptr[index] = (relu6) ? (MSMIN(6, MSMAX(0, output_ptr[index]))) : (output_ptr[index]);
    }
  }
  return;
}

void MatrixSub(const float *a_ptr, const float *b_ptr, float *dst, size_t a_stride, size_t b_stride, size_t c_stride,
               size_t row, size_t col) {
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      int a_index = r * a_stride + c;
      int b_index = r * b_stride + c;
      int c_index = r * c_stride + c;
      dst[c_index] = a_ptr[a_index] - b_ptr[b_index];
    }
  }
  return;
}

void MatrixMulAdd(float *m11, float *m12, float *m21, float *m22, float *tmp, size_t stride, size_t row, size_t col) {
  MatrixAdd(m11, m12, tmp, stride, stride, stride, row, col);
  MatrixAdd(m21, m12, m21, stride, stride, stride, row, col);
  MatrixAdd(m12, m22, m12, stride, stride, stride, row, col);
  MatrixAdd(m22, m22, m21, stride, stride, stride, row, col);
  MatrixAdd(m12, m11, m12, stride, stride, stride, row, col);
  return;
}