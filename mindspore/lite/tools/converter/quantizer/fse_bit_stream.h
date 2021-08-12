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

#ifndef LITE_FSEBITSTREAM_H
#define LITE_FSEBITSTREAM_H
#include <cstdint>

namespace mindspore::lite::quant {
class BitStream {
 public:
  BitStream() = default;

  BitStream(int32_t curr_chunk_index, uint64_t curr_chunk, int8_t curr_bit_count, uint64_t *chunks, int chunk_count)
      : curr_chunk_index(curr_chunk_index),
        curr_chunk(curr_chunk),
        curr_bit_count(curr_bit_count),
        chunks(chunks),
        chunk_count(chunk_count){};

  static BitStream Create(int bit_capacity);

  static void Free(BitStream *bit_stream);

  static void Empty(BitStream *bit_stream);

  static int64_t Pop(BitStream *bit_stream, uint8_t bit_count);

  static void Push(BitStream *bit_stream, int64_t state, uint8_t bit_count);

  static void Flush(BitStream *bit_stream);

  int32_t curr_chunk_index{0};  // the index of the next chunk that we will write to
  uint64_t curr_chunk{0};
  int8_t curr_bit_count{0};   // the number of bits that are currently written in the register.
  uint64_t *chunks{nullptr};  // the actual memory
  int chunk_count{0};         // the number of chunks
};
}  // namespace mindspore::lite::quant
#endif  // LITE_FSEBITSTREAM_H
