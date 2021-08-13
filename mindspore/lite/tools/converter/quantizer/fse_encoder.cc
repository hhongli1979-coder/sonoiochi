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

#include "tools/converter/quantizer/fse_encoder.h"
#include <cstdint>
#include <memory>
#include <cmath>
#include "mindspore/core/ir/dtype/type_id.h"
#include "src/common/log_adapter.h"
#include "include/errorcode.h"

namespace mindspore::lite::quant {
// The function gives the index of most import `1` in the binary representation.
// e.g. for the number 00100 it gives 2.
int fse_count_bits(int32_t x) { return __builtin_clz(x) ^ 31; }

int FSEEncoder::FSECreateStatesForEncoding(uint16_t *nfreqs, int nfreqsc, int tablelog, uint32_t *dbitc,
                                           int16_t *dstate, uint16_t *codingtable, uint16_t *symtable) {
  int tablesize = 1 << tablelog;
  int tablemask = tablesize - 1;
  int step = ((tablesize >> 1) + (tablesize >> 3) + 3);
  int pos = 0;
  // Separate the same symbols, coding will be better if the same characters are distributed evenly across the table.
  for (int sym = 0; sym < nfreqsc; sym++) {
    for (int i = 0; i < nfreqs[sym]; i++) {
      symtable[pos] = sym;
      pos = (pos + step) & tablemask;
      while (pos > tablemask) pos = (pos + step) & tablemask;
    }
  }
  if (pos != 0) return 1;

  auto *cfreqs = (uint16_t *)malloc((nfreqsc + 2) * sizeof(uint16_t));
  cfreqs[0] = 0;
  for (int i = 1; i < nfreqsc + 1; i++) {
    cfreqs[i] = cfreqs[i - 1] + nfreqs[i - 1];
  }
  cfreqs[nfreqsc + 1] = cfreqs[nfreqsc] + 1;
  for (int i = 0; i < tablesize; i++) {
    uint16_t sym = symtable[i];
    codingtable[cfreqs[sym]] = tablesize + i;
    cfreqs[sym] += 1;
  }
  free(cfreqs);

  int total = 0;
  for (int sym = 0; sym < nfreqsc; sym++) {
    if (nfreqs[sym] >= 2) {
      int maxbitsout = tablelog - fse_count_bits(nfreqs[sym] - 1);
      int minstateplus = nfreqs[sym] << maxbitsout;
      dbitc[sym] = (maxbitsout << 16) - minstateplus;
      dstate[sym] = total - nfreqs[sym];
      total += nfreqs[sym];
    } else {
      // we assume minimum `nfreqs` is 1
      dbitc[sym] = (tablelog << 16) - (1 << tablelog);
      dstate[sym] = total - 1;
      total++;
    }
  }
  return 0;
}

int ConvertTensor2Quant(schema::TensorT *tensor_input, FSEQuant *quants) {
  std::vector<int16_t> dequants;
  for (int i = 0; i < tensor_input->data.size() / sizeof(int16_t); ++i) {
    auto data = static_cast<int16_t>(reinterpret_cast<int16_t *>(tensor_input->data.data())[i]);
    dequants.push_back(data);
  }

  int qmin = *min_element(dequants.begin(), dequants.end());
  int qmax = *max_element(dequants.begin(), dequants.end());
  int uncompressed_freqsc = qmax - qmin + 1;
  int *uncompressed_freqs = (int *)malloc(uncompressed_freqsc * sizeof(int));
  for (int i = 0; i < uncompressed_freqsc; i++) {
    uncompressed_freqs[i] = 0;
  }
  for (int i = 0; i < tensor_input->data.size() / sizeof(int16_t); i++) {
    auto data = static_cast<int16_t>(reinterpret_cast<int16_t *>(tensor_input->data.data())[i]);
    int q = data - qmin;
    uncompressed_freqs[q] += 1;
  }

  auto *uncompressed_freqs_to_compressed_sym = (uint16_t *)malloc(uncompressed_freqsc * sizeof(uint16_t));
  int sym = 0;
  for (int i = 0; i < uncompressed_freqsc; i++) {
    if (uncompressed_freqs[i]) {
      if (sym >= MAX_SYMS) return 1;  // too many symbols!
      uncompressed_freqs_to_compressed_sym[i] = sym;
      quants->freqs[sym] = uncompressed_freqs[i];
      quants->centroids[sym] =
        tensor_input->quantParams.front()->varCorr * tensor_input->quantParams.front()->scale * (i + qmin) +
        tensor_input->quantParams.front()->meanCorr;
      sym++;
    }
  }
  quants->sz = sym;
  quants->symsc = tensor_input->data.size() / sizeof(int16_t);
  quants->syms = (uint16_t *)malloc(quants->symsc * sizeof(uint16_t));
  for (int i = 0; i < quants->symsc; i++) {
    auto data = static_cast<int16_t>(reinterpret_cast<int16_t *>(tensor_input->data.data())[i]);
    int q = data - qmin;
    sym = uncompressed_freqs_to_compressed_sym[q];
    quants->syms[i] = sym;
  }
  free(uncompressed_freqs_to_compressed_sym);
  free(uncompressed_freqs);
  return 0;
}

int FSEEncoder::Compress(schema::TensorT *tensor_input) {
  int table_log = 0;
  FSEQuant quants;
  ConvertTensor2Quant(tensor_input, &quants);
  NormalizeFrequency(&quants, &table_log);
  BitStream bs;
  int ret;
  ret = bs.Create(16 * quants.symsc);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "BitStream Create failed.";
    return ret;
  }
  ret = FSEEncode(&bs, quants.syms, quants.symsc, quants.freqs, quants.sz, table_log);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "FSE Encode failed.";
    return RET_ERROR;
  }
  bs.Flush();
  // Serializing to out:
  ret = SerializingToOut(tensor_input, &bs, quants, table_log);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Serializing To Out failed.";
    return ret;
  }
  bs.Free();
  free(quants.syms);
  return RET_OK;
}

uint16_t FSEEncoder::FSEEncodeSymbolGetNewState(BitStream *bs, uint16_t sym, uint16_t state, uint32_t *dbitc,
                                                int16_t *dstate, uint16_t *codingtable) {
  // It is to determine the number of bits to flush.
  // This is basically one of 2 values, n or n+1, depending on state crossing a threshold.
  uint8_t bitsout = (state + dbitc[sym]) >> 16;
  bs->Push(state, bitsout);
  // subrangeID = state >> nbBitsOut
  return codingtable[(state >> bitsout) + dstate[sym]];
}

int getmaxix(const uint16_t *arr, int arrc) {
  float max = -INFINITY;
  int ix = -1;
  for (int i = 0; i < arrc; i++) {
    if (arr[i] > max) {
      max = arr[i];
      ix = i;
    }
  }
  return ix;
}

void FSEEncoder::NormalizeFrequency(FSEQuant *q, int *table_log) {
  // The higher the number, the more accurate we'll be to the shannon entropy,
  // but also the larger the table, so `+3` is a good compromise.
  *table_log = std::min(MAX_TABLE_LOG, fse_count_bits((uint32_t)q->sz) + 3);
  int new_table_size = 1 << (*table_log);
  int curr_table_size = 0;
  for (int i = 0; i < q->sz; i++) curr_table_size += q->freqs[i];

  // normalize
  int updated_table_size = 0;
  float rat = ((float)new_table_size) / curr_table_size;
  for (int i = 0; i < q->sz; i++) {
    q->freqs[i] = std::max(1, static_cast<int>(floorf(0.5 + rat * q->freqs[i])));
    updated_table_size += q->freqs[i];
  }

  // If the sum of the symbol frequencies is not equal to the power of two (almost always),
  // then the frequencies need to be normalized-they must be proportionally reduced (or increased) so that the power of
  // two is obtained in total.
  // shrink
  while (updated_table_size > new_table_size) {
    int max_ix = getmaxix(q->freqs, q->sz);
    q->freqs[max_ix]--;
    updated_table_size--;
  }

  // grow
  if (updated_table_size < new_table_size) {
    int max_ix = getmaxix(q->freqs, q->sz);
    q->freqs[max_ix] += new_table_size - updated_table_size;
  }
}

// Encoding is therefore just a repeat of this process :
// - get Symbol to encode
// - look at current state value
// - determine nbBits, flush them
// - determine sub-Range Id
// - look for Symbol position of same Id : you get your next state
int FSEEncoder::FSEEncode(BitStream *bs, uint16_t *data, int datac, uint16_t *nfreqs, int nfreqsc, int tablelog) {
  int tablesize = 1 << tablelog;
  // symbolTT.deltaNbBits stores a value which, when added with state,
  // makes the result of >> 16 produces either n or n+1, as required.
  auto *dbitc = (uint32_t *)malloc(nfreqsc * sizeof(uint32_t));
  for (int i = 0; i < nfreqsc; i++) dbitc[i] = 0;
  // symbolTT.deltaFindState provides the offset to find the correct segment into the table.
  auto *dstate = (int16_t *)malloc(nfreqsc * sizeof(int16_t));
  for (int i = 0; i < nfreqsc; i++) dstate[i] = 0;
  // nextStateTable with symbol
  auto *codingtable = (uint16_t *)malloc(tablesize * sizeof(uint16_t));
  for (int i = 0; i < tablesize; i++) codingtable[i] = 0;
  // position with symbol
  auto *symtable = (uint16_t *)malloc(tablesize * sizeof(uint16_t));
  for (int i = 0; i < tablesize; i++) symtable[i] = 0;
  int res = FSECreateStatesForEncoding(nfreqs, nfreqsc, tablelog, dbitc, dstate, codingtable, symtable);
  if (res == 0) {
    uint16_t state = tablesize;
    // The results of the 1st symbol encoding is not flushed to the bitstream,
    // It is just to get a valid 1 st state.
    state = FSEEncodeSymbolGetNewState(bs, data[0], state, dbitc, dstate, codingtable);
    bs->Empty();
    for (int i = 0; i < datac; i++) {
      state = FSEEncodeSymbolGetNewState(bs, data[i], state, dbitc, dstate, codingtable);
    }
    bs->Push(state - tablesize, tablelog);
  }
  free(dbitc);
  free(dstate);
  free(codingtable);
  free(symtable);
  return res;
}

int FSEEncoder::SerializingToOut(schema::TensorT *tensor_input, BitStream *bs, const FSEQuant &quants, int table_log) {
  auto max_size = tensor_input->data.size() * 2;
  auto *out8 = static_cast<uint8_t *>(malloc(max_size));
  if (out8 == nullptr) {
    MS_LOG(ERROR) << "malloc memory failed.";
    return RET_ERROR;
  }
  int offset = 0;
  *((uint16_t *)&out8[offset]) = (uint16_t)quants.sz;
  offset += sizeof(uint16_t);
  *((uint16_t *)&out8[offset]) = (uint16_t)table_log;
  offset += sizeof(uint16_t);
  int chunksc = bs->GetCurrChunkIndex() + 2;
  *((uint32_t *)&out8[offset]) = (uint32_t)chunksc;
  offset += sizeof(uint32_t);
  for (int j = 0; j < quants.sz; j++) {
    *((uint16_t *)&out8[offset]) = (uint16_t)quants.freqs[j];
    offset += sizeof(uint16_t);
  }
  while (offset % 8 != 0) {
    *((uint16_t *)&out8[offset]) = (uint16_t)0;
    offset += sizeof(uint16_t);
  }
  for (int j = 0; j < quants.sz; j++) {
    *((float *)&out8[offset]) = (float)quants.centroids[j];
    offset += sizeof(float);
  }
  while (offset % 8 != 0) {
    *((uint16_t *)&out8[offset]) = (uint16_t)0;
    offset += sizeof(uint16_t);
  }
  for (int j = 0; j < bs->GetCurrChunkIndex() + 1; j++) {
    *((uint64_t *)&out8[offset]) = (uint64_t)bs->GetChunks()[j];
    offset += sizeof(uint64_t);
  }
  *((uint64_t *)&out8[offset]) = (uint64_t)bs->GetCurrChunk();
  offset += sizeof(uint64_t);
  *((uint8_t *)&out8[offset]) = (uint8_t)bs->GetCurrBitCount();
  offset += sizeof(uint8_t);
  //  *out_sz_in_bytes = offset;
  if ((int)offset < (int)tensor_input->data.size()) {
    tensor_input->data.resize(offset);
    if (memcpy_s(tensor_input->data.data(), offset, out8, offset) != EOK) {
      MS_LOG(ERROR) << "memcpy failed.";
    }
  }
  MS_LOG(ERROR) << tensor_input->name << ":"
                << " origin size:" << tensor_input->data.size() << " compressed size:" << offset
                << " ratio:" << 1.0 * tensor_input->data.size() / offset;
  tensor_input->quantParams.clear();
  tensor_input->weightQunatCompressType = schema::WeightQunatCompressType_FSE;
  tensor_input->dataType = TypeId::kNumberTypeFloat32;
  free(out8);
  return RET_OK;
}

}  // namespace mindspore::lite::quant