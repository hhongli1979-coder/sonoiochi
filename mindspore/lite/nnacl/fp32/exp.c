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

#include "nnacl/fp32/exp.h"
#include <math.h>
#include "nnacl/errorcode.h"

int Exp(float *input_ptr, float *output_ptr, int size, ExpParameter *param) {
  float base = param->base_;
  float scale = param->scale_;
  float shift = param->shift_;
  for (int i = 0; i < size; ++i) {
    float exponent = shift + scale * input_ptr[i];
    output_ptr[i] = powf(base, exponent);
  }
  return NNACL_OK;
}

int Exp_e(float *input_ptr, float *output_ptr, int size, ExpParameter *param) {
  float scale = param->scale_;
  float shift = param->shift_;
  for (int i = 0; i < size; ++i) {
    float exponent = shift + scale * input_ptr[i];
    output_ptr[i] = expf(exponent);
  }
  return NNACL_OK;
}
