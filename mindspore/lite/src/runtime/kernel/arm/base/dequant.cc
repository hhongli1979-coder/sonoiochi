/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <queue>
#include "math.h"
#include "src/runtime/kernel/arm/base/dequant.h"

namespace mindspore::kernel {
float *DequantUtil::DequantWeight(lite::Tensor *input_tensor) {
  MS_ASSERT(input_tensor != nullptr);
  if (input_tensor->data_type() != kNumberTypeInt8 && input_tensor->data_type() != kNumberTypeInt16) {
    MS_LOG(ERROR) << "Conv weight input type error." << input_tensor->data_type();
    return nullptr;
  }
  if (input_tensor->GetQuantParams().empty()) {
    MS_LOG(ERROR) << "No quant param.";
    return nullptr;
  }
  if (input_tensor->data_type() == kNumberTypeInt16) {
    return DequantData<int16_t>(input_tensor);
  } else {
    return DequantData<int8_t>(input_tensor);
  }
}

void *DequantUtil::UnPackToInt8(const schema::Tensor *input_tensor, std::vector<int8_t> *weight_unpack_vec) {
  auto quant_params = input_tensor->quantParams();
  if (quant_params == nullptr) {
    MS_LOG(ERROR) << "low bits quantparams is empty.";
  }
  auto weight_data = input_tensor->data()->data();
  int packSize = input_tensor->data()->size();
  int originBit = quant_params->Get(0)->numBits();
  std::queue<bool> unpack_bit_data;
  for (int i = 0; i < packSize; ++i) {
    uint8_t tmp = weight_data[i];
    bool isLast = i == packSize - 1;
    auto ret = UnPackUtil(originBit, tmp, &unpack_bit_data, isLast);
    weight_unpack_vec->emplace_back(ret);
  }
  return weight_unpack_vec;
}

int8_t DequantUtil::UnPackUtil(int originBit, const uint8_t &packedData, std::queue<bool> *unpackBitData, bool isLast) {
  uint8_t uint8_result = 0;
  int8_t result = 0;
  bool recycle = true;
  UnPackFromUint8ToOrigin(const_cast<uint8_t &>(packedData), unpackBitData);
  while (static_cast<int>(unpackBitData->size()) >= originBit && recycle == true) {
    for (int k = 0; k < originBit; k++) {
      bool bitTmp = unpackBitData->front();
      uint8_result = (static_cast<int>(bitTmp) << k) + uint8_result;
      unpackBitData->pop();
    }
    result = uint8_result - (uint8_t)pow(2, originBit - 1);
    recycle = false;
  }
  if (isLast) {
    int remainder = unpackBitData->size();
    for (int i = 0; i < remainder; i++) {
      bool bit = unpackBitData->front();
      uint8_result = (static_cast<int>(bit) << i) + uint8_result;
      unpackBitData->pop();
    }
    result = uint8_result - (uint8_t)pow(2, originBit - 1);
  }
  return result;
}

void DequantUtil::UnPackFromUint8ToOrigin(const uint8_t &packedData, std::queue<bool> *unpackBitData) {
  auto n = packedData;
  int bitCount = 0;
  while (bitCount < 8) {
    bool a = n % 2;
    n = n >> 1;
    bitCount++;
    unpackBitData->push(a);
  }
}

}  // namespace mindspore::kernel
