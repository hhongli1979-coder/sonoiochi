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

#ifndef MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_CDUA_IMPL_QUANT_H_
#define MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_CDUA_IMPL_QUANT_H_

#include <cstdint>
struct BitStreamState {
  int32_t curr_chunk_index{-1};  // the index of the next chunk that we will write to
  uint64_t curr_chunk{0};
  int8_t curr_bit_count{0};  // the number of bits that are currently written in the register.
};

void DeQuantWithPerLayer(const int8_t *input, float *output, int element_cnt, float scale, int zp, cudaStream_t stream);
void DeQuantWithPerChannel(const int8_t *input, float *output, int element_cnt, const float *scale, const int *zp,
                           size_t stride, size_t bucket_count, cudaStream_t stream);
void FSEDeCompressed(BitStreamState *bs, const uint64_t *chunks, float *out, int out_count,
                     const uint16_t *states_table, const uint8_t *bit_count_table, const uint16_t *symbol_table,
                     const float *centroids, size_t table_log, cudaStream_t stream);
#endif  // MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_CDUA_IMPL_ACTIVATION_H_
