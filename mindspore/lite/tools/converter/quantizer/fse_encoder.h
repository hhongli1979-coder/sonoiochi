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

#ifndef LITE_FSE_ENCODER_H
#define LITE_FSE_ENCODER_H

#include <vector>
#include "tools/converter/quantizer/fse_bit_stream.h"
#include "tools/converter/quantizer/fix_bit_weight_quantizer.h"
namespace mindspore::lite::quant {
constexpr int MAX_SYMS = 65534;
constexpr int MAX_TABLE_LOG = 16;
typedef struct {
  uint16_t *syms;             // the place to store the quantized tensor
  int symsc;                  // the number of symbols that exist
  float centroids[MAX_SYMS];  // the mean of all the numbers that got quantized into it
  uint16_t freqs[MAX_SYMS];   // holds the number of times each symbol appears in `*syms`
  int sz;                     // the number of entries in `syms`
} Quants;

class FSEEncoder {
 public:
  FSEEncoder() = default;
  ~FSEEncoder() = default;
  int compress(schema::TensorT *tensor_input, void *out, int *out_sz_in_bytes);

 private:
  int fse_create_states_for_encoding(uint16_t *nfreqs, int nfreqsc, int tablelog, uint32_t *dbitc, int16_t *dstate,
                                     uint16_t *codingtable, uint16_t *symtable);
  uint16_t fse_encode_symbol_get_new_state(BitStream *bs, uint16_t sym, uint16_t state, uint32_t *dbitc,
                                           int16_t *dstate, uint16_t *codingtable);

  // Encoding is therefore just a repeat of this process :
  // - get Symbol to encode
  // - look at current state value
  // - determine nbBits, flush them
  // - determine sub-Range Id
  // - look for Symbol position of same Id : you get your next state
  int fse_encode(BitStream *bs, uint16_t *data, int datac, uint16_t *nfreqs, int nfreqsc, int tablelog);

  void normalize_freqs(Quants *q, int *table_log);
};
}  // namespace mindspore::lite::quant
#endif  // LITE_FSE_ENCODER_H
