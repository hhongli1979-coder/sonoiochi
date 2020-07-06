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
void MatrixAdd(const float *matDataA, const float *matDataB, float *matDataC, size_t aStride, size_t bStride,
               size_t cStride, size_t width, size_t height) {
  return;
}

void IndirectGemmFp32_8x8(float *output, const float *input, const float *weight, const float *bias, size_t step,
                          size_t ic4, size_t output_channel, size_t offset, size_t mode, size_t relu, size_t relu6) {
#ifdef strassen_matmul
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
      value = value + bias[c];
      value = (relu) ? (MSMAX(0, value)) : (value);
      value = (relu6) ? (MSMIN(6, MSMAX(0, value))) : (value);
      output[r * offset + c] = value;
    }
  }
#endif

#ifdef conv3x3
  int tile_num = 8;
  if (mode) {
    for (int i = 0; i < tile_num; i++) {
      int input_tile_offset = i * C4NUM;
      int output_tile_offset = i * output_channel * 16;
      for (int j = 0; j < output_channel; j++) {
        int oc8_block = j / 8;
        int oc8_res = j % 8;
        int weight_oc_offset = oc8_block * 16 * ic4 * C4NUM * 8 + oc8_res;
        // todo nc4hw4 -> nhwc
        int out_oc_offset = output_tile_offset + oc8_block * 16 * C8NUM + oc8_res;

        for (int n = 0; n < step; n++) {
          int input_kw_offset = input_tile_offset + n * ic4 * C4NUM * tile_num;
          int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * 8;
          int output_kw_offset = out_oc_offset + n * C8NUM;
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
    //    for (int i = 0; i < tile_num; i++) {
    //      int input_tile_offset = i * C4NUM;
    //      int output_tile_offset = i * output_channel * 16;
    //      for (int j = 0; j < output_channel; j++) {
    //        int oc4_block = j / 4;
    //        int oc4_res = j % 4;
    //        int weight_oc_offset = oc4_block * 16 * ic4 * C4NUM * 4 + oc4_res;
    //        // todo nc4hw4 -> nhwc
    //        int out_oc_offset = output_tile_offset + j;
    //
    //        for (int n = 0; n < step; n++) {
    //          int input_kw_offset = input_tile_offset + n * ic4 * C4NUM * tile_num;
    //          int weight_kw_offset = weight_oc_offset + n * ic4 * C4NUM * 4;
    //          int output_kw_offset = out_oc_offset + n * output_channel;
    //          float acc = 0;
    //
    //          for (int k = 0; k < ic4; k++) {
    //            int input_ic4_offset = input_kw_offset + k * tile_num * C4NUM;
    //            int weight_ic4_offset = weight_kw_offset + k * C4NUM * 4;
    //            for (int m = 0; m < 4; m++) {
    //              int input_ic_offset = input_ic4_offset + m;
    //              int weight_ic_offset = weight_ic4_offset + m * 4;
    //              acc += (weight + weight_ic_offset)[0] * (input + input_ic_offset)[0];
    //            }
    //          }
    //
    //          (output + output_kw_offset)[0] = acc;
    //        }
    //      }
    //    }
  } else {
  }
#endif
}
#endif
