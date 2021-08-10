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

#include "tools/converter/quantizer/fse_bit_stream.h"
#include <memory>

namespace mindspore::lite::quant {

BitStream BitStream::bs_create(int bitcapacity) {
  int chunkc = (bitcapacity >> 6);
  BitStream bs = {-1, 0, 0, (uint64_t *)malloc(chunkc * sizeof(uint64_t)), chunkc};
  for (int i = 0; i < chunkc; ++i) bs.chunks[i] = 0;
  return bs;
}

void BitStream::bs_free(BitStream *bs) {
  bs->curr_chunkix = -1;
  bs->curr_chunk = 0;
  bs->curr_bitc = 0;
  free(bs->chunks);
  bs->chunks = nullptr;
  bs->chunkc = 0;
}

void BitStream::bs_empty(BitStream *bs) {
  bs->curr_chunkix = -1;
  bs->curr_chunk = 0;
  bs->curr_bitc = 0;
  for (int i = 0; i < bs->chunkc; i++) bs->chunks[i] = 0;
}

int64_t BitStream::bs_pop(BitStream *bs, uint8_t bitc) {
  int64_t right = bs->curr_chunk >> (64 - bs->curr_bitc);
  int64_t res = right & ((1 << bitc) - 1);
  bs->curr_bitc -= bitc;
  if (bs->curr_bitc > 0) {
    // most likely branch
    return res;
  }
  if (bs->curr_bitc == 0) {
    // not so often...
    if (bs->curr_chunkix > -1) {
      // rare...
      bs->curr_bitc = 64;
      bs->curr_chunk = bs->chunks[bs->curr_chunkix--];
    }
    return res;
  }
  // sad path :(
  bs->curr_bitc += bitc;
  bs->curr_chunk = bs->chunks[bs->curr_chunkix--];
  right |= (bs->curr_chunk & ((1 << (bitc - bs->curr_bitc)) - 1)) << bs->curr_bitc;
  bs->curr_bitc = 64 - (bitc - bs->curr_bitc);
  return right;
}

void BitStream::bs_push(BitStream *bs, int64_t x, uint8_t bitc) {
  bs->curr_bitc += bitc;
  if (bs->curr_bitc <= 64) {
    // happy path, no split
    bs->curr_chunk = (bs->curr_chunk << bitc) | (x & ((1 << bitc) - 1));
    if (bs->curr_bitc == 64) {
      // flush (rare)
      bs->chunks[++bs->curr_chunkix] = bs->curr_chunk;
      bs->curr_chunk = 0;
      bs->curr_bitc = 0;
    }
  } else {
    // split, rare
    int leftbits = bs->curr_bitc - 64;
    int rightbits = bitc - leftbits;
    bs->curr_chunk = (bs->curr_chunk << rightbits) | ((x >> leftbits) & ((1 << rightbits) - 1));
    // flush left
    bs->chunks[++bs->curr_chunkix] = bs->curr_chunk;
    bs->curr_chunk = x & ((1 << leftbits) - 1);
    bs->curr_bitc = leftbits;
  }
}

void BitStream::bs_flush(BitStream *bs) { bs->curr_chunk <<= 64 - bs->curr_bitc; }
}  // namespace mindspore::lite::quant