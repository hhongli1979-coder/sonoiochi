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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_PACK_H
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_PACK_H

#ifdef ENABLE_FP16
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/conv_parameter.h"

#define C4NUM 4
#define C8NUM 8
#define BLOCK 4
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define UP_ROUND(x, y) (((x) + (y) - (1)) / (y) * (y))

#ifdef ENABLE_FP16
void Im2ColPackUnit(float16_t *input_data, ConvParameter *conv_param, float16_t *packed_input, int real_cal_num,
                    int block_index);

void Im2ColPack(float16_t *input_data, ConvParameter *conv_param, Packed *packed_input);

void PackWeight(float16_t *weight_data, ConvParameter *conv_param, Packed *packed_weight);

void PackWeightToC8(const float16_t *origin_weight_data, float16_t *packed_weight_data, ConvParameter *conv_param);
#endif
void Im2ColPackUnit(float *input_data, ConvParameter *conv_param, float *packed_input, int real_cal_num,
                    int block_index);

void Im2ColPackUnit(uint8_t *input_data, ConvParameter *conv_param, uint8_t *packed_input, int real_cal_num,
                    int block_index);

void Im2ColPack(uint8_t *input_data, ConvParameter *conv_param, Packed *packed_input);

void StrassenPackA(const float *src, float *dst, int row, int col, int stride);

void StrassenPackB(const float *src, float *dst, int row, int col, int stride);

void StrassenUnPackC(const float *src, float *dst, int row, int col, int stride);

void PackWeight(float *weight_data, ConvParameter *conv_param, Packed *packed_weight);

void PackWeight(uint8_t *weight_data, ConvParameter *conv_param, Packed *packed_weight);

void PackWeightToC8(const uint8_t *origin_weight_data, int16_t *packed_weight_data, ConvParameter *conv_param);

void PackWeightToC4(const float *origin_weight_data, float *packed_weight_data, ConvParameter *conv_param);

inline void UnpackToChw(float *src_ptr, float *dst_ptr, int channel, int h, int w) {
  int cur = 0;
  for (int i = 0; i < channel; i++) {
    auto plane = i / BLOCK;
    auto offset = i % BLOCK;
    auto src_plane = plane * h * w * BLOCK + src_ptr;
    for (int j = 0; j < h * w; j++) {
      dst_ptr[cur++] = src_plane[j * BLOCK + offset];
    }
  }
}

inline void UnpackToHwc(float *src_ptr, float *dst_ptr, int channel, int h, int w) {
  int cur = 0;
  for (int j = 0; j < h * w; j++) {
    for (int i = 0; i < channel; i++) {
      auto plane = i / BLOCK;
      auto offset = i % BLOCK;
      auto src_plane = plane * h * w * BLOCK + src_ptr;
      dst_ptr[cur++] = src_plane[j * BLOCK + offset];
    }
  }
}

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_PACK_H
