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

#ifndef LITE_FIX_BIT_WEIGHT_QUANTIZER_H
#define LITE_FIX_BIT_WEIGHT_QUANTIZER_H
#include <cstdint>
#include <vector>
#include <cmath>
#include "schema/inner/model_generated.h"
#include "src/common/log_adapter.h"
#include "include/errorcode.h"

namespace mindspore::lite::quant {
typedef struct {
  int status;
  float dx;
} BinaryErorrSearchResult;

typedef struct {
  float min;
  float max;
} MinMax;

class FixBitWeightQuantizer {
 public:
  explicit FixBitWeightQuantizer(float target_relative_err = 0.01, float target_search_tolerance = 0.01,
                                 int max_search_iters = 100)
      : target_relative_err(target_relative_err),
        target_search_tolerance(target_search_tolerance),
        max_search_iters(max_search_iters){};
  ~FixBitWeightQuantizer() = default;

  int Quant(float *weights, std::vector<int64_t> shape, int preferred_dim,
            std::vector<schema::QuantParamT> *quant_params, std::vector<int16_t> *quant_datas);
 private:
  // the error is currently measured per channel.
  // it could be measured per layer but it would be less good.
  // the `preferred` dim should point to the output channels dimension.
  float measure_quantization_error(float *weights, const int shape[4], int dims, int preferred_dim, float dx);

  MinMax getminmax(const float *arr, int arrc);

  int quantize_by_dx(const float *weights, int weightsc, float dx, schema::QuantParamT *quant_params,
                     std::vector<int16_t> *quant_datas);

  BinaryErorrSearchResult binary_search_for_quantization_step(float *weights, int shape[4], int dims, int preferred_dim,
                                                              int maxiters, float target_err, float rel_tol);

 private:
  float varCorr{0};
  float meanCorr{0};
  float target_relative_err;
  float target_search_tolerance;
  int max_search_iters;
};
}  // namespace mindspore::lite::quant
#endif  // LITE_FIX_BIT_WEIGHT_QUANTIZER_H
