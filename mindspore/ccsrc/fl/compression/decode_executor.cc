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

#include "fl/compression/decode_executor.h"

namespace mindspore {
namespace fl {
namespace compression {

void DecodeExecutor::Shuffle(std::vector<int> &vec, int &seed) {
  seed = ((seed + M) * A) % M;
  size_t size = vec.size();
  for (size_t i = 0; i < size; ++i) {
    // generate random number in (0, 1)
    double rand = double(seed) / M1 + 0.5;
    // update seed
    seed = (seed * A) % M;

    size_t j = size_t(rand * double(size - i)) + i;
    int temp = vec[i];
    vec[i] = vec[j];
    vec[j] = temp;
  }
}

std::vector<int> DecodeExecutor::ConstructMaskArray(int seed, float upload_sparse_rate, size_t param_num) {
  size_t retain_num = size_t(float(param_num) * upload_sparse_rate);
  if (retain_num == 0) {
    MS_LOG(WARNING) << "The retain_num is 0, and upload_sparse_rate is too small.";
  }
  std::vector<int> mask_array(param_num, 0);
  for (size_t i = 0; i < retain_num; ++i) {
    mask_array[i] = 1;
  }

  Shuffle(mask_array, seed);
  return mask_array;
}

std::vector<std::vector<float>> DecodeExecutor::DeQuantSparseDiff(
  const std::vector<CompressFeatureMap>& compress_feature_maps, size_t num_bits, float upload_sparse_rate, int seed,
  const std::vector<std::string>& name_vec, size_t data_size) {
  std::vector<std::vector<float>> decompress_feature_maps;
  std::vector<std::vector<float>> empty_feature_maps;
  // verify
  if (num_bits != 8) {
    MS_LOG(WARNING) << "The num_bits must be 8.";
    return empty_feature_maps;
  }
  if (upload_sparse_rate <= 0.0f || upload_sparse_rate > 1.0f) {
    MS_LOG(WARNING) << "The upload_sparse_rate must be in (0, 1].";
    return empty_feature_maps;
  }
  if (name_vec.size() == 0) {
    MS_LOG(WARNING) << "The size of name_vec must be larger than 0.";
    return empty_feature_maps;
  }
  if (compress_feature_maps.size() == 0) {
    MS_LOG(WARNING) << "The compress_feature_maps is empty.";
    return empty_feature_maps;
  }

  // origin parameters
  std::vector<size_t> shape_vec;
  size_t param_num = 0;
  const auto &iter_to_model = mindspore::fl::server::ModelStore::GetInstance().iteration_to_model();
  size_t latest_iter_num = iter_to_model.rbegin()->first;
  std::map<std::string, AddressPtr> feature_maps =
    mindspore::fl::server::ModelStore::GetInstance().GetModelByIterNum(latest_iter_num);
  // get shape vector and number of upload parameters and last weights
  std::vector<std::vector<float>> last_weights;
  for (const auto & name : name_vec) {
    if (feature_maps.count(name) == 0) {
      MS_LOG(WARNING) << "The name: " << name << " is not in model!";
      return empty_feature_maps;
    }
    size_t shape = feature_maps[name]->size / sizeof(float);
    shape_vec.emplace_back(shape);
    param_num += shape;

    float *weight_data = reinterpret_cast<float *>(feature_maps[name]->addr);
    std::vector<float> last_weight(shape);
    for (size_t i = 0; i < shape; ++i) {
      last_weight[i] = weight_data[i];
    }
    last_weights.emplace_back(last_weight);
  }
  MS_LOG(INFO) << "Compression get last weights success!";

  // quant decode
  auto temp1 = float(1 << num_bits) - 1.0f;
  auto temp2 = float(1 << (num_bits - 1));
  std::vector<float> de_min_max_feature_map;
  for (auto compress_feature_map : compress_feature_maps) {
    float min_val = compress_feature_map.min_val;
    float max_val = compress_feature_map.max_val;
    float scale_val = float(max_val - min_val) / temp1 + 1e-10f;
    size_t size = compress_feature_map.compress_data.size();
    for (size_t i = 0; i < size; ++i) {
      de_min_max_feature_map.emplace_back((float(compress_feature_map.compress_data[i]) + temp2) * scale_val + min_val);
    }
  }
  MS_LOG(INFO) << "Compression quant decode success!";

  // sparse decode
  std::vector<int> mask_array = ConstructMaskArray(seed, upload_sparse_rate, param_num);
  size_t index = 0;
  size_t de_min_max_feature_map_index = 0;
  for (const auto & shape : shape_vec) {
    std::vector<float> feature_map(shape);
    for (size_t i = 0; i < shape; ++i) {
      if (index >= mask_array.size()) {
        MS_LOG(WARNING) << "The mask_array and parameter shape is not matched.";
        return empty_feature_maps;
      }
      if (mask_array[index] == 1) {
        if (de_min_max_feature_map_index >= de_min_max_feature_map.size()) {
          MS_LOG(WARNING) << "The number of upload parameters is too small.";
          return empty_feature_maps;
        }
        feature_map[i] = de_min_max_feature_map[de_min_max_feature_map_index];
        de_min_max_feature_map_index += 1;
      } else {
        feature_map[i] = 0.0f;
      }
      index += 1;
    }
    decompress_feature_maps.emplace_back(feature_map);
  }
  MS_LOG(INFO) << "Compression sparse decode success!";

  // difference decode
  for (size_t i = 0; i < decompress_feature_maps.size(); ++i) {
    size_t feature_size = decompress_feature_maps[i].size();
    for (size_t j = 0; j < feature_size; ++j) {
      decompress_feature_maps[i][j] = decompress_feature_maps[i][j] + data_size * last_weights[i][j];
    }
  }
  MS_LOG(INFO) << "Compression difference decode success!";

  return decompress_feature_maps;
}

std::vector<std::vector<float>> DecodeExecutor::Decode(
  const std::vector<CompressFeatureMap>& compress_feature_maps, schema::CompressType upload_compress_type,
  float upload_sparse_rate, int seed, const std::vector<std::string>& name_vec, size_t data_size) {
  std::vector<std::vector<float>> decompress_feature_maps;
  if (upload_compress_type == schema::CompressType_DIFF_SPARSE_QUANT) {
    decompress_feature_maps = DeQuantSparseDiff(compress_feature_maps, 8, upload_sparse_rate, seed, name_vec, data_size);
  }
  return decompress_feature_maps;
}

}  // namespace compression
}  // namespace fl
}  // namespace mindspore
