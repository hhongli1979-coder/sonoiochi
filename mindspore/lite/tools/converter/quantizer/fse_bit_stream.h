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

  BitStream(int32_t curr_chunkix, uint64_t curr_chunk, int8_t curr_bitc, uint64_t *chunks, int chunkc)
      : curr_chunkix(curr_chunkix), curr_chunk(curr_chunk), curr_bitc(curr_bitc), chunks(chunks), chunkc(chunkc){};

  static BitStream bs_create(int bitcapacity);

  static void bs_free(BitStream *bs);

  static void bs_empty(BitStream *bs);

  static int64_t bs_pop(BitStream *bs, uint8_t bitc);

  static void bs_push(BitStream *bs, int64_t x, uint8_t bitc);

  static void bs_flush(BitStream *bs);

  int32_t curr_chunkix{0};  // the index of the next chunk that we will write to
  uint64_t curr_chunk{0};
  int8_t curr_bitc{0};        // the number of bits that are currently written in the register.
  uint64_t *chunks{nullptr};  // the actual memory
  int chunkc{0};              // the number of chunks
};
}  // namespace mindspore::lite::quant
#endif  // LITE_FSEBITSTREAM_H
