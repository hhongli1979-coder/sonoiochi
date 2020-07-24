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

#include "src/backend/arm/opclib/nchw2nhwc.h"

void Nchw2Nhwc(float *input_ptr, float *output_ptr, int *dims_nhwc) {
  int dims_n = dims_nhwc[0];
  int dims_h = dims_nhwc[1];
  int dims_w = dims_nhwc[2];
  int dims_c = dims_nhwc[3];

  for (int n = 0; n < dims_n; n++) {
    for (int c = 0; c < dims_c; c++) {
      for (int h = 0; h < dims_h; h++) {
        for (int w = 0; w < dims_w; w++) {
          int nhwc_index = n * dims_h * dims_w * dims_c + h * dims_w * dims_c + w * dims_c + c;
          int nchw_index = n * dims_c * dims_h * dims_w + c * dims_h * dims_w + h * dims_w + w;
          output_ptr[nhwc_index] = input_ptr[nchw_index];
        }
      }
    }
  }
  return;
}

