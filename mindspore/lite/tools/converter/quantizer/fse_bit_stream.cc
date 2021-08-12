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
BitStream BitStream::Create(int bit_capacity) {
  int chunk_count = (bit_capacity >> 6);
  BitStream bs = {-1, 0, 0, (uint64_t *)malloc(chunk_count * sizeof(uint64_t)), chunk_count};
  for (int i = 0; i < chunk_count; ++i) {
    bs.chunks[i] = 0;
  }
  return bs;
}

void BitStream::Free(BitStream *bit_stream) {
  bit_stream->curr_chunk_index = -1;
  bit_stream->curr_chunk = 0;
  bit_stream->curr_bit_count = 0;
  bit_stream->chunk_count = 0;
  if (bit_stream->chunks != nullptr) {
    free(bit_stream->chunks);
    bit_stream->chunks = nullptr;
  }
}

void BitStream::Empty(BitStream *bit_stream) {
  bit_stream->curr_chunk_index = -1;
  bit_stream->curr_chunk = 0;
  bit_stream->curr_bit_count = 0;
  for (int i = 0; i < bit_stream->chunk_count; i++) {
    bit_stream->chunks[i] = 0;
  }
}

int64_t BitStream::Pop(BitStream *bit_stream, uint8_t bit_count) {
  int64_t right = bit_stream->curr_chunk >> (64 - bit_stream->curr_bit_count);
  int64_t res = right & ((1 << bit_count) - 1);
  bit_stream->curr_bit_count -= bit_count;
  if (bit_stream->curr_bit_count > 0) {
    // most likely branch
    return res;
  }
  if (bit_stream->curr_bit_count == 0) {
    // not so often...
    if (bit_stream->curr_chunk_index > -1) {
      // rare...
      bit_stream->curr_bit_count = 64;
      bit_stream->curr_chunk = bit_stream->chunks[bit_stream->curr_chunk_index--];
    }
    return res;
  }
  // sad path :(
  bit_stream->curr_bit_count += bit_count;
  bit_stream->curr_chunk = bit_stream->chunks[bit_stream->curr_chunk_index--];
  right |= (bit_stream->curr_chunk & ((1 << (bit_count - bit_stream->curr_bit_count)) - 1))
           << bit_stream->curr_bit_count;
  bit_stream->curr_bit_count = 64 - (bit_count - bit_stream->curr_bit_count);
  return right;
}

void BitStream::Push(BitStream *bit_stream, int64_t state, uint8_t bit_count) {
  bit_stream->curr_bit_count += bit_count;
  if (bit_stream->curr_bit_count <= 64) {
    // happy path, no split
    bit_stream->curr_chunk = (bit_stream->curr_chunk << bit_count) | (state & ((1 << bit_count) - 1));
    if (bit_stream->curr_bit_count == 64) {
      // flush (rare)
      bit_stream->chunks[++bit_stream->curr_chunk_index] = bit_stream->curr_chunk;
      bit_stream->curr_chunk = 0;
      bit_stream->curr_bit_count = 0;
    }
  } else {
    // split, rare
    int leftbits = bit_stream->curr_bit_count - 64;
    int rightbits = bit_count - leftbits;
    bit_stream->curr_chunk = (bit_stream->curr_chunk << rightbits) | ((state >> leftbits) & ((1 << rightbits) - 1));
    // flush left
    bit_stream->chunks[++bit_stream->curr_chunk_index] = bit_stream->curr_chunk;
    bit_stream->curr_chunk = state & ((1 << leftbits) - 1);
    bit_stream->curr_bit_count = leftbits;
  }
}

void BitStream::Flush(BitStream *bit_stream) { bit_stream->curr_chunk <<= 64 - bit_stream->curr_bit_count; }
}  // namespace mindspore::lite::quant