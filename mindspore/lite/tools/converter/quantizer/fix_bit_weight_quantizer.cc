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

#include "tools/converter/quantizer/fix_bit_weight_quantizer.h"
#include <cmath>

namespace mindspore::lite::quant {

// the error is currently measured per channel.
// it could be measured per layer but it would be less good.
// the `preferred` dim should point to the output channels dimension.
float FixBitWeightQuantizer::measure_quantization_error(float *weights, const int shape[4], int dims, int preferred_dim,
                                                        float dx) {
  int numel = 1;
  for (int i = 0; i < dims; i++) {
    numel *= shape[i];
  }
  int bucketc = shape[preferred_dim];
  float *norms2 = (float *)malloc(bucketc * sizeof(float));
  float *dnorms2 = (float *)malloc(bucketc * sizeof(float));
  for (int i = 0; i < bucketc; i++) {
    norms2[i] = 0.0;
    dnorms2[i] = 0.0;
  }
  double average_dequant = 0;
  double average_raw = 0;
  float *dequant_datas = (float *)malloc(numel * sizeof(float));
  int bucket_volume = 1;
  for (int i = preferred_dim; i < dims; i++) {
    bucket_volume *= shape[i];
  }
  for (int i = 0; i < numel; i++) {
    float dequant = dx * (floorf(weights[i] / dx + 0.5));
    dequant_datas[i] = dequant;
    average_raw += weights[i];
    average_dequant += dequant;
  }
  // mean
  average_dequant = average_dequant / numel;
  average_raw = average_raw / numel;
  // std
  double variance_dequant = 0;
  double variance_raw = 0;
  for (int i = 0; i < numel; i++) {
    variance_dequant += std::pow(dequant_datas[i] - average_dequant, 2);
    variance_raw += std::pow(weights[i] - average_raw, 2);
  }
  variance_dequant = std::sqrt(variance_dequant / numel);
  variance_raw = std::sqrt(variance_raw / numel);
  varCorr = variance_raw / variance_dequant;
  meanCorr = average_raw - average_dequant * varCorr;

  for (int i = 0; i < numel; i++) {
    int bucket = (i / bucket_volume) % bucketc;
    norms2[bucket] += weights[i] * weights[i];
    float dequant = varCorr * (dx * (floorf(weights[i] / dx + 0.5))) + meanCorr;
    float d = weights[i] - dequant;
    dnorms2[bucket] += d * d;
  }

  int c = 0;
  float t = 1e-10;
  for (int i = 0; i < bucketc; i++) {
    if (norms2[i] < 1.0e-10) continue;
    c += 1;
    t += sqrtf(dnorms2[i] / norms2[i]);
  }
  free(dequant_datas);
  free(norms2);
  free(dnorms2);
  return t / (c + 1e-7);
}

MinMax FixBitWeightQuantizer::getminmax(const float *arr, int arrc) {
  MinMax min_max = {INFINITY, -INFINITY};
  for (int i = 0; i < arrc; i++)
    if (arr[i] > min_max.max)
      min_max.max = arr[i];
    else if (arr[i] < min_max.min)
      min_max.min = arr[i];
  return min_max;
}

BinaryErorrSearchResult FixBitWeightQuantizer::binary_search_for_quantization_step(float *weights, int shape[4],
                                                                                   int dims, int preferred_dim,
                                                                                   int maxiters, float target_err,
                                                                                   float rel_tol) {
  int numel = 1;
  for (int i = 0; i < dims; i++) numel *= shape[i];
  MinMax mm = getminmax(weights, numel);
  if (mm.max < mm.min + 1.0e-5) {
    return {0, static_cast<float>(std::fabs(mm.max) + (float)1.0e-5)};
  }
  // start a binary search
  float curr_dx = (mm.max - mm.min) * target_err;
  float right_hs_dx = curr_dx * 2.0;
  while (measure_quantization_error(weights, shape, dims, preferred_dim, right_hs_dx) < target_err) {
    right_hs_dx *= 2.0;
  }
  float left_hs_dx = curr_dx / 2.0;
  while (measure_quantization_error(weights, shape, dims, preferred_dim, left_hs_dx) > target_err) {
    left_hs_dx /= 2.0;
  }
  int iterc = 0;
  BinaryErorrSearchResult res = {0, curr_dx};
  while (true) {
    float curr_err = measure_quantization_error(weights, shape, dims, preferred_dim, res.dx);
    if (std::fabs(curr_err - target_err) / target_err < rel_tol) return res;
    if (iterc > maxiters) {
      res.status = 1;
      return res;
    }
    if (curr_err > target_err)
      right_hs_dx = res.dx;
    else
      left_hs_dx = res.dx;
    res.dx = (left_hs_dx + right_hs_dx) / 2.0;
    iterc += 1;
  }
}

int FixBitWeightQuantizer::Quant(float *weights, std::vector<int64_t> shape, int preferred_dim,
                                 std::vector<schema::QuantParamT> *quant_params, std::vector<int16_t> *quant_datas) {
  int weightc = 1;
  int dims = shape.size();
  int ishape[4] = {0, 0, 0, 0};
  for (int i = 0; i < dims; i++) {
    weightc *= shape[i];
    ishape[i] = shape[i];
  }

  BinaryErorrSearchResult br = binary_search_for_quantization_step(
    weights, ishape, dims, preferred_dim, max_search_iters, target_relative_err, target_search_tolerance);
  if (br.status != 0) {
    MS_LOG(ERROR) << "reached_max_iters";
    return RET_ERROR;
  }
  schema::QuantParamT quant_param;
  int qr = quantize_by_dx(weights, weightc, br.dx, &quant_param, quant_datas);
  if (qr != 0) {
    MS_LOG(ERROR) << "quant failed.";
    return RET_ERROR;
  }

  // It is used to caculate the Shannon entropy.
  quant_params->push_back(quant_param);
  return RET_OK;
}

int FixBitWeightQuantizer::quantize_by_dx(const float *weights, int weightsc, float dx,
                                          schema::QuantParamT *quant_params, std::vector<int16_t> *quant_datas) {
  for (int i = 0; i < weightsc; i++) {
    auto q = static_cast<int>(floorf(weights[i] / dx + 0.5));
    quant_datas->at(i) = q;
  }
  quant_params->meanCorr = meanCorr;
  quant_params->varCorr = varCorr;
  quant_params->scale = dx;
  quant_params->zeroPoint = 0;
  quant_params->numBits = 0;
  quant_params->inited = true;
  return RET_OK;
}
}  // namespace mindspore::lite::quant