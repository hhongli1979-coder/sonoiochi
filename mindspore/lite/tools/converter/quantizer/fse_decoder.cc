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
int FSEDecoder::FSECreateStatesForDecoding(uint16_t *_nfreqs, int nfreqsc, int tablelog, uint16_t *newx, uint8_t *bitc,
                                           uint16_t *symtable) {
  int tablesize = 1 << tablelog;
  int tablemask = tablesize - 1;
  int step = ((tablesize >> 1) + (tablesize >> 3) + 3);
  int pos = 0;
  for (int sym = 0; sym < nfreqsc; sym++) {
    for (int i = 0; i < _nfreqs[sym]; i++) {
      symtable[pos] = sym;
      pos = (pos + step) & tablemask;
      while (pos > tablemask) pos = (pos + step) & tablemask;
    }
  }
  if (pos != 0) {
    return RET_ERROR;
  }
  // defensive copy to not mutate nfreqs:
  uint16_t *nfreqs = (uint16_t *)malloc(nfreqsc * sizeof(uint16_t));
  for (int i = 0; i < nfreqsc; i++) {
    nfreqs[i] = _nfreqs[i];
  }
  for (int i = 0; i < tablesize; i++) {
    uint16_t sym = symtable[i];
    uint16_t x = nfreqs[sym];
    nfreqs[sym] += 1;

    bitc[i] = tablelog - (__builtin_clz(x) ^ 31);
    newx[i] = (x << bitc[i]) - tablesize;
  }
  free(nfreqs);
  return RET_OK;
}

int FSEDecoder::FSEDecode(BitStream *bs, float *buff, int buffc, uint16_t *nfreqs, int nfreqsc, const float *centroids,
                          int tablelog) {
  int tablesize = 1 << tablelog;
  uint16_t *newx = (uint16_t *)malloc(tablesize * sizeof(uint16_t));
  for (int i = 0; i < tablesize; i++) newx[i] = 0;
  uint8_t *bitc = (uint8_t *)malloc(tablesize * sizeof(uint8_t));
  for (int i = 0; i < tablesize; i++) bitc[i] = 0;
  uint16_t *symtable = (uint16_t *)malloc(tablesize * sizeof(uint16_t));
  for (int i = 0; i < tablesize; i++) symtable[i] = 0;
  auto status = FSECreateStatesForDecoding(nfreqs, nfreqsc, tablelog, newx, bitc, symtable);
  int remaining_buffc;
  if (status == 0) {
    uint16_t state = BitStream::bs_pop(bs, tablelog);
    while ((bs->curr_chunkix >= 0) || (bitc[state] == 0) || (bs->curr_bitc > 0)) {
      if (buffc == 0) {
        remaining_buffc = buffc;
        status = 0;
        return status;
      }
      buff[--buffc] = centroids[symtable[state]];
      state = newx[state] + BitStream::bs_pop(bs, bitc[state]);
    }
  }
  remaining_buffc = buffc;
  int ret = RET_OK;
  if (status != 0) {
    MS_LOG(ERROR) << "internal_err";
    ret = RET_ERROR;
  }
  if (remaining_buffc < 0) {
    MS_LOG(ERROR) << "out_buffer_too_small";
    ret = RET_ERROR;
  }
  if (remaining_buffc > 0) {
    MS_LOG(ERROR) << "out_sz_too_large";
    ret = RET_ERROR;
  }
  free(newx);
  free(bitc);
  free(symtable);
  return ret;
}

// NOTE:
// `out_sz` must be exactly equal to the decoded tensor size
// Otherwise expect error `out_buffer_too_large` or `out_buffer_too_small`
int FSEDecoder::Decompress(void *data, int data_sz_in_bytes, float *output, int out_sz) {
  // deserialize from `data`:
  BitStream bs;

  int i = 0;
  uint8_t *data8 = (uint8_t *)data;

  int nfreqsc = *((uint16_t *)&data8[i]);
  i += 2;
  int tablelog = *((uint16_t *)&data8[i]);
  i += 2;
  bs.chunkc = *((uint32_t *)&data8[i]);
  bs.curr_chunkix = bs.chunkc - 2;
  i += 4;
  uint16_t *nfreqs = (uint16_t *)&data8[i];
  i += nfreqsc * sizeof(uint16_t);
  i = ((i + 7) >> 3) << 3;
  float *centroids = (float *)&data8[i];
  i += nfreqsc * sizeof(float);
  i = ((i + 7) >> 3) << 3;
  bs.chunks = (uint64_t *)&data8[i];
  i += (bs.curr_chunkix + 1) * sizeof(uint64_t);
  bs.curr_chunk = *((uint64_t *)&data8[i]);
  i += 8;
  bs.curr_bitc = *((uint8_t *)&data8[i]);

  auto res = FSEDecode(&bs, output, out_sz, nfreqs, nfreqsc, centroids, tablelog);
  if (res != RET_OK) {
    MS_LOG(ERROR) << "FSE Decode failed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant