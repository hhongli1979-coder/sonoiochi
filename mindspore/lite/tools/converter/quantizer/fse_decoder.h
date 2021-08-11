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

#ifndef LITE_FSE_DECODER_H
#define LITE_FSE_DECODER_H

#include <cstdint>
#include "tools/converter/quantizer/fse_bit_stream.h"
#include "tools/converter/quantizer/fse_bit_stream.h"

namespace mindspore::lite::quant {
class FSEDecoder {
 public:
  FSEDecoder() = default;
  ~FSEDecoder() = default;

  int Decompress(void *data, int data_sz_in_bytes, float *output, int out_sz);

 private:
  int FSEDecode(BitStream *bs, float *buff, int buffc, uint16_t *nfreqs, int nfreqsc, const float *centroids,
                int tablelog);
  int FSECreateStatesForDecoding(uint16_t *_nfreqs, int nfreqsc, int tablelog, uint16_t *newx, uint8_t *bitc,
                                 uint16_t *symtable);
};
}  // namespace mindspore::lite::quant
#endif  // LITE_FSE_DECODER_H
