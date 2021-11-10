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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_STATISTIC_UTILS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_STATISTIC_UTILS_H_

#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include "tools/converter/quantizer/quantize_util.h"
#include "include/errorcode.h"
#include "include/ms_tensor.h"
#include "src/tensor.h"
#include "src/common/log_adapter.h"
#include "mindspore/core/ir/anf.h"
#include "nnacl/op_base.h"
#include "src/weight_decoder.h"

namespace mindposre::lite {
template <typename T>
T GetMinValue(const std::vector<T> &datas) {
  MS_ASSERT(!datas.empty());
  return *min_element(datas.begin(), datas.end());
}

template <typename T>
T GetMaxValue(const std::vector<T> &datas) {
  MS_ASSERT(!datas.empty());
  return *max_element(datas.begin(), datas.end());
}

template <typename T>
float Quantile(const std::vector<T> &datas, float q) {
  MS_ASSERT(q >= 0.0f && q <= 1.0f);
  std::vector<T> bak_data(datas);
  std::sort(bak_data.begin(), bak_data.end());
  const int n = bak_data.size();
  float id = (n - 1) * q;
  int lo = std::floor(id);
  int hi = std::ceil(id);
  float qs = bak_data.at(lo);
  float h = (id - lo);
  return (1.0 - h) * qs + h * bak_data.at(hi);
}

template <typename T>
float GetMeanValue(const std::vector<T> &datas) {
  MS_ASSERT(!datas.empty());
  float sum = std::accumulate(std::begin(datas), std::end(datas), 0.0);
  float mean = sum / datas.size();
  return mean;
}

template <typename T>
float GetVarValue(const std::vector<T> &datas) {
  MS_ASSERT(!datas.empty());
  float mean = GetMeanValue(datas);
  float accumulate = 0.0;
  std::for_each(std::begin(datas), std::end(datas),
                [&](const float data) { accumulate += (data - mean) * (data - mean); });
  float var = sqrt(accumulate / (datas.size() - 1));
  return var;
}

template <typename T>
float GetSparsity(const std::vector<T> &datas) {
  MS_ASSERT(!datas.empty());
  auto zero_nums = std::count(datas.begin(), datas.end(), 0);
  return 1.0 * zero_nums / datas.size();
}

// r = (q - Z) * S
inline float GetDequantLowerBound(double scale, int zero_point, int bits) {
  int q_min = mindspore::lite::QuantMin(bits, false);
  float r = (q_min - zero_point) * scale;
  return r;
}

// r = (q - Z) * S
inline float GetDequantUpperBound(double scale, int zero_point, int bits) {
  int q_max = mindspore::lite::QuantMax(bits, false);
  float r = (q_max - zero_point) * scale;
  return r;
}

// pass origin origin data and quant param to calculate overflow rate.
template <typename T>
float GetClipRate(const std::vector<mindspore::lite::LiteQuantParam> &quant_params, int input_index,
                  const std::vector<T> &origin_datas, const std::vector<int> &dims, int preferred_dim) {
  MS_ASSERT(!origin_datas.empty());
  size_t clip_nums = 0;

  std::vector<float> lower_bounds;
  std::vector<float> upper_bounds;
  for (auto &param : quant_params) {
    float lower_bound = GetDequantLowerBound(param.scale, param.zeroPoint, param.bitNum);
    float upper_bound = GetDequantUpperBound(param.scale, param.zeroPoint, param.bitNum);
    lower_bounds.push_back(lower_bound);
    upper_bounds.push_back(upper_bound);
  }

  for (size_t i = 0; i < origin_datas.size(); ++i) {
    auto bucket_index = mindspore::lite::GetBucketIndex(dims, preferred_dim, input_index);
    MS_ASSERT(bucket_index < lower_bounds.size());
    auto data = origin_datas.at(i);
    if (data < lower_bounds.at(bucket_index) || data > upper_bounds.at(bucket_index)) {
      MS_LOG(ERROR) << " data:" << data << " lower_bounds:" << lower_bounds.at(bucket_index)
                    << " upper_bounds:" << upper_bounds.at(bucket_index);
      clip_nums++;
    }
  }
  return 1.0f * clip_nums / origin_datas.size();
}

template <typename T>
float CosSimilarity(const T *vector_a, const T *vector_b, size_t size) {
  MS_ASSERT(vector_a.size() == vector_b.size());
  float dot_sum = 0;
  float sum_a = 0;
  float sum_b = 0;
  for (size_t i = 0; i < size; i++) {
    if (std::is_same<T, float>::value && ((std::isnan(vector_a[i]) || std::isinf(vector_a[i])) ||
                                          (std::isnan(vector_b[i]) || std::isinf(vector_b[i])))) {
      MS_LOG(ERROR) << "tensor has nan or inf data, compare fail";
      return 0;
    }
    dot_sum += vector_a[i] * vector_b[i];
    sum_a += vector_a[i] * vector_a[i];
    sum_b += vector_b[i] * vector_b[i];
  }
  if (std::fabs(sum_a) < 0.0000001 && std::fabs(sum_b) < 0.0000001) {
    return 1;
  }
  if (std::fabs(sum_a) * std::fabs(sum_b) < 0.0000001) {
    return 0;
  }
  return dot_sum / (std::sqrt(sum_a) * std::sqrt(sum_b));
}
}  // namespace mindposre::lite
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_STATISTIC_UTILS_H_
