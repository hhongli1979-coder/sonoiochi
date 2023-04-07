/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_CONV2D_COMMON_URILS_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_CONV2D_COMMON_URILS_H_

#include <algorithm>
#include <string>
#include <vector>
#include <utility>
#include <map>
#include <unordered_map>

#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"

namespace mindspore {
namespace kernel {

constexpr int kDimSize = 4;
constexpr int kMaxFormatNameSize = 32;

struct Conv2DParamsKey {
  int64_t group;
  cudnnDataType_t cudnn_data_type;
  int pad_list[kDimSize];
  int stride[kDimSize];
  int dilation[kDimSize];
  int64_t input_shape[kDimSize];
  int64_t filter_shape[kDimSize];
  int64_t output_shape[kDimSize];
  char data_format[kMaxFormatNameSize];
  char pad_mode[kMaxFormatNameSize];
};

std::ostream &operator<<(std::ostream &stream, const Conv2DParamsKey conv2d_params_key);

template <typename T>
struct Conv2DParamsValue {
  T algo_;
  size_t input_size_;
  size_t filter_size_;
  size_t output_size_;
  size_t workspace_size_;
  size_t padded_size_;
};

// default values recommended by http://isthe.com/chongo/tech/comp/fnv/
const uint32_t kPrime = 0x01000193;  //   16777619
const uint32_t kSeed = 0x811C9DC5;   // 2166136261
struct Conv2DParamsHash {
  std::size_t operator()(const Conv2DParamsKey &params) const {
    auto ptr = reinterpret_cast<char*>(&params);
    uint32_t value = kSeed;
    for (size_t i = 0; i < sizeof(Conv2DParamsKey); ++i) {
      value = (ptr[i] ^ value) * kPrime;
    }
    return static_cast<size_t>(value);
  }
};

struct Conv2DParamsEqual {
  bool operator()(const Conv2DParamsKey &a, const Conv2DParamsKey &b) const {
    return memcmp((const void *)&a, (const void *)&b, sizeof(Conv2DParamsKey)) == 0;
  }
};

template <typename T>
struct Conv2DParamsCache {
  std::mutex mutex;
  std::unordered_map<Conv2DParamsKey, T, Conv2DParamsHash, Conv2DParamsEqual> map;
  bool find(const Conv2DParamsKey &key_params, T *results) {
    std::lock_guard<std::mutex> guard(mutex);
    auto it = map.find(key_params);
    if (it == map.end()) {
      return false;
    }
    *results = it->second;
    return true;
  }
  void insert(const Conv2DParamsKey &key_params, const T &results) {
    std::lock_guard<std::mutex> guard(mutex);
    map[key_params] = results;
  }
};

void SetConv2DParamsKey(Conv2DParamsKey *conv2d_params_key, const int64_t &group,
                        const cudnnDataType_t &cudnn_data_type, const std::vector<int> &pad_list,
                        const std::vector<int> &stride, const std::vector<int> &dilation,
                        const std::vector<int64_t> &in_shape, const std::vector<int64_t> &output_shape,
                        const std::vector<int64_t> &filter_shape, const string &data_format, const string &pad_mode);

template <typename T>
void SetConv2DParamsValue(Conv2DParamsValue<T> *conv2d_params_value, const T &algo, const size_t &input_size,
                          const size_t &filter_size, const size_t &output_size, const size_t &workspace_size,
                          const size_t &padded_size);

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_NN_CONV2D_COMMON_URILS_H_
