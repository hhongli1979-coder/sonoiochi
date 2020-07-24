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

#ifndef ENABLE_ARM
void MatrixAdd(const float *a_ptr, const float *b_ptr, float *dst, size_t a_stride, size_t b_stride, size_t c_stride,
               size_t row, size_t col) {
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      int a_index = c * a_stride + r * C4NUM;
      int b_index = c * b_stride + r * C4NUM;
      int c_index = c * c_stride + r * C4NUM;
      for (int i = 0; i < C4NUM; i++) {
        dst[c_index + i] = a_ptr[a_index + i] + b_ptr[b_index + i];
      }
    }
  }
  return;
}

void MatrixSub(const float *a_ptr, const float *b_ptr, float *dst, size_t a_stride, size_t b_stride, size_t c_stride,
               size_t row, size_t col) {
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      int a_index = c * a_stride + r * C4NUM;
      int b_index = c * b_stride + r * C4NUM;
      int c_index = c * c_stride + r * C4NUM;
      for (int i = 0; i < C4NUM; i++) {
        dst[c_index + i] = a_ptr[a_index + i] - b_ptr[b_index + i];
      }
    }
  }
  return;
}

void IndirectGemmFp32(float *output, const float *input, const float *weight, const float *bias, size_t step, int ic4,
                      int output_channel, size_t offset, size_t relu, size_t relu6) {
  for (int i = 0; i < TILE_NUM; i++) {
    int input_tile_offset = i * C4NUM;
    int output_tile_offset = i * output_channel;
    for (int j = 0; j < output_channel; j++) {
      int oc8_block = j / C8NUM;
      int oc8_res = j % C8NUM;
      int weight_oc_offset = oc8_block * step * ic4 * C4NUM * C8NUM + oc8_res;
      int out_oc_offset = output_tile_offset + j;

      float acc = 0;
      for (int n = 0; n < step; n++) {
        int input_kw_offset = input_tile_offset + n * ic4 * C4NUM * TILE_NUM;
        int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * C8NUM;

        for (int k = 0; k < ic4; k++) {
          int input_ic4_offset = input_kw_offset + k * TILE_NUM * C4NUM;
          int weight_ic4_offset = weight_kw_offset + k * C4NUM * C8NUM;
          for (int m = 0; m < C4NUM; m++) {
            int input_ic_offset = input_ic4_offset + m;
            int weight_ic_offset = weight_ic4_offset + m * C8NUM;
            acc += (weight + weight_ic_offset)[0] * (input + input_ic_offset)[0];
          }
        }
      }
      acc += bias[j];
      if (relu) {
        acc = acc > 0 ? acc : 0;
      } else if (relu6) {
        if (acc < 0) {
          acc = 0;
        } else if (acc > 6) {
          acc = 6;
        } else {
        }
      }
      (output + out_oc_offset)[0] = acc;
    }
  }
}

void IndirectGemmFp32_8x8(float *output, const float *input, const float *weight, const float *bias, size_t step,
                          size_t ic4, size_t output_channel, size_t offset, size_t mode, size_t writeC4, size_t relu,
                          size_t relu6) {
  int oc4 = UP_DIV(output_channel, C4NUM);
  if (mode && writeC4) {
    for (int i = 0; i < TILE_NUM; i++) {
      int input_tile_offset = i * C4NUM;
      int output_tile_offset = i * oc4 * C4NUM * step;
      for (int j = 0; j < output_channel; j++) {
        int oc4_block = j / 4;
        int oc4_res = j % 4;
        int oc8_block = oc4_block / 2;
        int oc8_res = oc4_block % 2;
        int weight_oc_offset = oc8_block * step * ic4 * C4NUM * C8NUM + oc8_res * C4NUM + oc4_res;
        int out_oc_offset = output_tile_offset + oc4_block * step * C4NUM + oc4_res;

        for (int n = 0; n < step; n++) {
          int input_kw_offset = input_tile_offset + n * ic4 * C4NUM * TILE_NUM;
          int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * C8NUM;
          int output_kw_offset = out_oc_offset + n * C4NUM;
          float acc = 0;

          for (int k = 0; k < ic4; k++) {
            int input_ic4_offset = input_kw_offset + k * TILE_NUM * C4NUM;
            int weight_ic4_offset = weight_kw_offset + k * C4NUM * C8NUM;
            for (int m = 0; m < 4; m++) {
              int input_ic_offset = input_ic4_offset + m;
              int weight_ic_offset = weight_ic4_offset + m * C8NUM;
              acc += (weight + weight_ic_offset)[0] * (input + input_ic_offset)[0];
            }
          }
          (output + output_kw_offset)[0] = acc;
        }
      }
    }
  } else if (mode) {
    IndirectGemmFp32_Comm(output, input, weight, ic4, C8NUM, output_channel, offset);
  } else {
    IndirectGemmFp32(output, input, weight, bias, step, ic4, output_channel, offset, relu, relu6);
  }
}
#endif

void ReluFp32(float *data, int ele_num) {
  for (int i = 0; i < ele_num; i++) {
    if (data[i] < 0) {
      data[i] = 0;
    } else {
      // do nothing
    }
  }
}

void Relu6Fp32(float *data, int ele_num) {
  for (int i = 0; i < ele_num; i++) {
    if (data[i] < 0) {
      data[i] = 0;
    } else if (data[i] > 6) {
      data[i] = 6;
    } else {
      // do nothing
    }
  }
}

void PostConvFuncFp32C4(float *out_ptr, const float *bias_ptr, size_t output_channel, size_t plan_size, bool is_relu,
                        bool is_relu6) {
  size_t oc4 = UP_ROUND(output_channel, C4NUM);
#ifndef ENABLE_ARM64
  for (int oc = 0; oc < oc4; oc++) {
    for (int hw = 0; hw < plan_size; hw++) {
      float *out = out_ptr + oc * plan_size * C4NUM + hw * C4NUM;
      for (int i = 0; i < 4; i++) {
        if (bias_ptr != nullptr) {
          out[i] = out[i] + bias_ptr[i + oc * C4NUM];
        }
        out[i] = (is_relu) ? (MSMAX(0, out[i])) : (out[i]);
        out[i] = (is_relu6) ? (MSMIN(6, MSMAX(0, out[i]))) : (out[i]);
      }
    }
  }
#else
  if (bias_ptr != nullptr) {
    if (is_relu) {
      BiasAddRelu(bias_ptr, out_ptr, oc4, plan_size);
    } else if (is_relu6) {
      BiasAddRelu6(bias_ptr, out_ptr, oc4, plan_size);
    } else {
      BiasAdd(bias_ptr, out_ptr, oc4, plan_size);
    }
  } else {
    if (is_relu) {
      Relu(out_ptr, oc4 * plan_size);
    } else if (is_relu6) {
      Relu6(out_ptr, oc4 * plan_size);
    } else {
      // do nothing
    }
  }
#endif
  return;
}

void MatrixMultiAdd(float *c11, float *c12, float *c21, float *c22, float *x_ptr, size_t row, size_t col,
                    size_t c_stride, size_t x_stride) {
  /* U2 = P1 + P6 */
  MatrixAdd(x_ptr, c12, c12, x_stride, c_stride, c_stride, row, col);
  /* U3 = U2 + P7 */
  MatrixAdd(c12, c21, c21, c_stride, c_stride, c_stride, row, col);
  /* U4 = U2 + P5 */
  MatrixAdd(c12, c22, c12, c_stride, c_stride, c_stride, row, col);
  /* U7 = U3 + P5 */
  MatrixAdd(c21, c22, c22, c_stride, c_stride, c_stride, row, col);
  /* U5 = U4 + P3 */
  MatrixAdd(c12, c11, c12, c_stride, c_stride, c_stride, row, col);
  return;
}

void IndirectGemmFp32_Comm(float *output, const float *input, const float *weight, size_t ic4, size_t hw, size_t oc,
                           size_t offset) {
  for (int r = 0; r < hw; r++) {
    for (int c = 0; c < oc; c++) {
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
  return;
}

void PostFuncInt8(const int32_t *in, const int32_t *bias, int8_t *out, size_t oc, size_t plane, int oc8, int plane8,
                  double multiplier, int32_t zp, int8_t mini, int8_t maxi) {
  /*  (int32_t)row8x8-major * multiplier + bias  =>  (int8)relu  =>  (int8_t)row-major  */
  for (int r = 0; r < plane; r++) {
    for (int c = 0; c < oc; c++) {
      int c8div = c / 8, c8mod = c % 8;
      int src_index = c8div * plane8 * 8 + r * 8 + c8mod;
      int dst_index = r * oc + c;
      int32_t value = round((in[src_index] + bias[c]) * multiplier) + zp;
      value = MSMIN(maxi, value);
      value = MSMAX(mini, value);
      out[dst_index] = (int8_t)value;
    }
  }
  return;
}
