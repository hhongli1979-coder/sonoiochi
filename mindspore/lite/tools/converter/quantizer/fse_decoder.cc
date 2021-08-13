/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <memory>
#include "tools/converter/quantizer/fse_decoder.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"

namespace mindspore::lite::quant {
int FSEDecoder::FSECreateStatesForDecoding(uint16_t *symbol_freqs, int symbol_freqs_count, int table_log,
                                           uint16_t *new_state, uint8_t *bit_count, uint16_t *symbol_table) {
  int tablesize = 1 << table_log;
  int tablemask = tablesize - 1;
  int step = ((tablesize >> 1) + (tablesize >> 3) + 3);
  int pos = 0;
  for (int sym = 0; sym < symbol_freqs_count; sym++) {
    for (int i = 0; i < symbol_freqs[sym]; i++) {
      symbol_table[pos] = sym;
      pos = (pos + step) & tablemask;
      while (pos > tablemask) pos = (pos + step) & tablemask;
    }
  }
  if (pos != 0) {
    return RET_ERROR;
  }
  // defensive copy to not mutate nfreqs:
  auto *nfreqs = (uint16_t *)malloc(symbol_freqs_count * sizeof(uint16_t));
  for (int i = 0; i < symbol_freqs_count; i++) {
    nfreqs[i] = symbol_freqs[i];
  }
  for (int i = 0; i < tablesize; i++) {
    uint16_t sym = symbol_table[i];
    uint16_t x = nfreqs[sym];
    nfreqs[sym] += 1;

    bit_count[i] = table_log - (__builtin_clz(x) ^ 31);
    new_state[i] = (x << bit_count[i]) - tablesize;
  }
  free(nfreqs);
  return RET_OK;
}

int FSEDecoder::FSEDecode(BitStream *bs, float *buff, int buffc, uint16_t *nfreqs, int nfreqsc, const float *centroids,
                          int table_log) {
  int table_size = 1 << table_log;
  auto *states_table = (uint16_t *)malloc(table_size * sizeof(uint16_t));
  for (int i = 0; i < table_size; i++) {
    states_table[i] = 0;
  }
  int ret;
  auto *bitc = (uint8_t *)malloc(table_size * sizeof(uint8_t));
  for (int i = 0; i < table_size; i++) bitc[i] = 0;
  auto *symbol_table = (uint16_t *)malloc(table_size * sizeof(uint16_t));
  for (int i = 0; i < table_size; i++) symbol_table[i] = 0;
  ret = FSECreateStatesForDecoding(nfreqs, nfreqsc, table_log, states_table, bitc, symbol_table);
  if (ret == RET_OK) {
    uint16_t state = BitStream::Pop(bs, table_log);
    while ((bs->curr_chunk_index >= 0) || (bitc[state] == 0) || (bs->curr_bit_count > 0)) {
      if (buffc == 0) {
        return RET_OK;
      }
      buff[--buffc] = centroids[symbol_table[state]];
      state = states_table[state] + BitStream::Pop(bs, bitc[state]);
    }
  }
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "internal_err";
    ret = RET_ERROR;
  }
  int remaining_buff_count = buffc;
  if (remaining_buff_count < 0) {
    MS_LOG(ERROR) << "out_buffer_too_small";
    ret = RET_ERROR;
  }
  if (remaining_buff_count > 0) {
    MS_LOG(ERROR) << "out_sz_too_large";
    ret = RET_ERROR;
  }
  free(states_table);
  free(bitc);
  free(symbol_table);
  return ret;
}

// NOTE:
// `out_sz` must be exactly equal to the decoded tensor size
// Otherwise expect error `out_buffer_too_large` or `out_buffer_too_small`
int FSEDecoder::DeCompress(const schema::Tensor &src_tensor, Tensor *dst_tensor) {
  if (dst_tensor->MutableData() == nullptr) {
    MS_LOG(ERROR) << "tensor data is nullptr.";
    return RET_ERROR;
  }
  auto total_size = src_tensor.data()->size();
  float *output = static_cast<float *>(dst_tensor->data());
  int out_sz = dst_tensor->ElementsNum();
  // deserialize from `data`:
  BitStream bs;

  int i = 0;
  const auto *data8 = static_cast<const uint8_t *>(src_tensor.data()->data());

  int nfreqsc = *((uint16_t *)&data8[i]);
  i += 2;
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  int tablelog = *((uint16_t *)&data8[i]);
  i += 2;
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  bs.chunk_count = *((uint32_t *)&data8[i]);
  bs.curr_chunk_index = bs.chunk_count - 2;
  i += 4;
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  auto *nfreqs = (uint16_t *)&data8[i];
  i += nfreqsc * sizeof(uint16_t);
  i = ((i + 7) >> 3) << 3;
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  float *centroids = (float *)&data8[i];
  i += nfreqsc * sizeof(float);
  i = ((i + 7) >> 3) << 3;
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  bs.chunks = (uint64_t *)&data8[i];
  i += (bs.curr_chunk_index + 1) * sizeof(uint64_t);
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  bs.curr_chunk = *((uint64_t *)&data8[i]);
  i += 8;
  if (i > total_size) {
    MS_LOG(ERROR) << "index over total size"
                  << " index:" << i << " total size:" << total_size;
    return RET_ERROR;
  }
  bs.curr_bit_count = *((uint8_t *)&data8[i]);

  auto res = FSEDecode(&bs, output, out_sz, nfreqs, nfreqsc, centroids, tablelog);
  if (res != RET_OK) {
    MS_LOG(ERROR) << "FSE Decode failed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant