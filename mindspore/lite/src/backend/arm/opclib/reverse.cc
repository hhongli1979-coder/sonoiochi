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

#include "src/backend/arm/opclib/reverse.h"
#include <string.h>
#include "src/backend/arm/opclib/op_base.h"
#include "src/backend/arm/opclib/errorcode.h"

int Reverse(const float *input, int* innerCount, int* outerCount, float *tmp, int *strides, float *output, size_t size, ReverseParameter *param){
  (void)memcpy(output, input, size);
  int num_axis = param->num_axis_;
  int axis=0,area=0,inCount =0,outCount=0;
  for (int i = 0; i < num_axis; ++i) {
    axis = param->axis_[i];
    area = strides[i];
    inCount = innerCount[i];
    outCount = outerCount[i];
    for (int out = 0; out < outCount; ++out) {
      for (int in = 0; in < inCount / 2; ++in) {
        int leftOffset = out * inCount * area + in * area;
        (void)memcpy(tmp, output + leftOffset, area * sizeof(float));
        int rightOffset = out * inCount * area + area * (inCount - 1 - in);
        (void)memcpy(output + leftOffset, output + rightOffset, area * sizeof(float));
        (void)memcpy(output + rightOffset, tmp, area * sizeof(float));
      }
    }
  }
  return 0;
}
