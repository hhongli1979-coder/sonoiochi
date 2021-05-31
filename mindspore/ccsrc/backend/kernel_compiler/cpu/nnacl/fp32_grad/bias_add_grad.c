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
#include <string.h>
#include "nnacl/fp32_grad/bias_add_grad.h"

void BiasAddGrad(const float *input, float *output, const ArithmeticParameter *bias_param) {
  size_t nhw_size = 1;
  size_t channels = bias_param->in_shape0_[bias_param->ndim_ - 1];  // C in NHWC
  for (unsigned int i = 0; i < bias_param->ndim_ - 1; i++) {
    nhw_size *= bias_param->in_shape0_[i];
  }

  size_t total_size = channels * nhw_size;
  for (size_t c = 0; c < channels; ++c) {
    output[c] = 0;
    for (size_t offset = 0; offset < total_size; offset += channels) {
      output[c] += input[offset + c];
    }
  }
}
