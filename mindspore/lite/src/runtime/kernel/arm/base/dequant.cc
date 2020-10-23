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

void DequantUtil::UnPack(int8_t &packedData, std::vector<int8_t> &originData, std::queue<bool> &unpackBitData,
                         bool last_number) {
  size_t bitNum = 8;
  UnPackFromint8ToOrigin(packedData, unpackBitData);

  while (unpackBitData.size() > bitNum) {
    int32_t result = 0;
    for (uint8_t k = 0; k < bitNum; k++) {
      bool bitTmp = unpackBitData.front();
      result = (result << 1) + static_cast<int>(bitTmp);
      unpackBitData.pop();
    }
    originData.push_back(result);
  }
  if (last_number) {
    int32_t result = 0;
    int remain_size = unpackBitData.size();
    for (int i = 0; i < remain_size; ++i) {
      bool bitTmp = unpackBitData.front();
      result = (result << 1) + static_cast<int>(bitTmp);
      unpackBitData.pop();
    }
    originData.push_back(result);
  }
}
void DequantUtil::UnPackFromint8ToOrigin(int8_t &n, std::queue<bool> &unpackBitData) {
  int bitCount = 0;
  while (bitCount < 8) {
    bool a = n % 2;
    n = n >> 1;
    bitCount++;
    unpackBitData.push(a);
  }
}

}  // namespace mindspore::kernel
