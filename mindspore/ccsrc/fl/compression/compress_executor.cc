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

#include "fl/compression/compress_executor.h"

#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <algorithm>
#include <regex>
#include <map>
#include <utility>
#include <vector>

namespace mindspore {
namespace fl {
namespace compress {
bool CompressExecutor::EnableCompressWeight(const schema::CompressType compressType) {
  return kCompressTypeMap.count(compressType) > 0;
}

std::map<std::string, CompressWeight> CompressExecutor::construct_compress_weight(
  std::map<std::string, std::vector<float>> feature_maps, const schema::CompressType compressType) {
  std::map<std::string, CompressWeight> compressWeights;
  if (compressType == schema::CompressType_QUANT_MIN_MAX_8) {
    compressWeights = quant_min_max(feature_maps, kCompressTypeMap.at(compressType));
  }

  return compressWeights;
}

std::map<std::string, CompressWeight> CompressExecutor::quant_min_max(
  std::map<std::string, std::vector<float>> feature_maps, size_t num_bits) {
  std::map<std::string, CompressWeight> compressWeights;
  float temp1 = pow(2, num_bits) - 1;
  float temp2 = pow(2, num_bits - 1);
  std::map<std::string, std::vector<float>>::iterator iter;
  for (iter = feature_maps.begin(); iter != feature_maps.end(); iter++) {
    std::string weight_name = iter->first;
    float min_value = 1e10;
    float max_value = -min_value;
    for (const auto &feature : iter->second) {
      if (feature > max_value) {
        max_value = feature;
      }
      if (feature < min_value) {
        min_value = feature;
      }
    }
    float scale_value = (max_value - min_value) / temp1 + 1e-10;
    size_t size = iter->second.size();
    std::shared_ptr<int8_t[]> quant_params(new int8_t[size], std::default_delete<int8_t[]>());
    auto quant_params_ptr = quant_params.get();
    for (size_t i = 0; i < size; ++i) {
      *(quant_params_ptr + i) = int8_t(round((iter->second[i] - min_value) / scale_value - temp2));
    }
    CompressWeight compressWeight;
    compressWeight.compress_data = quant_params;
    compressWeight.min_val = min_value;
    compressWeight.max_val = max_value;
    compressWeight.compress_data_len = size;

    compressWeights.insert(std::make_pair(weight_name, compressWeight));
  }
  return compressWeights;
}

}  // namespace compress
}  // namespace fl
}  // namespace mindspore
