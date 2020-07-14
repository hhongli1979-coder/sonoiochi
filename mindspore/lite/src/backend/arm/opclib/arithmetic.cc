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
#include "src/backend/arm/opclib/arithmetic.h"

void TileOneDimension(float *inData, float *outData, int dim, size_t ndim, int *inShape, int *inStrides,
                      int *outStrides, int *multiple) {
  int srcDimSize = inShape[dim];
  if (dim == ndim - 1) {
    for (int i = 0; i < multiple[dim]; i++) {
      memcpy(outData, inData, srcDimSize * sizeof(float));
      outData += srcDimSize;
    }
    return;
  }
  for (size_t i = 0; i < srcDimSize; i++) {
    for (size_t j = 0; j < multiple[dim]; j++) {
      TileOneDimension(inData + inStrides[dim] * i, outData + outStrides[dim] * (i + j * srcDimSize), dim + 1, ndim,
                       inShape, inStrides, outStrides, multiple);
    }
  }
}

void ComputeStrides(int *shape, int *strides, int ndim) {
  int stride = 1;
  for (int i = ndim - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= shape[i];
  }
}

void TileDimensions(float *data0, float *data1, float *tile_data0, float *tile_data1, ArithmeticParameter *param) {
  for (auto i = 0; i < param->ndim_; i++) {
    param->multiples0_[i] = param->out_shape_[i] / param->in_shape0_[i];
    param->multiples1_[i] = param->out_shape_[i] / param->in_shape1_[i];
  }
  // cal strides
  ComputeStrides(param->in_shape0_, param->in_strides0_, param->ndim_);
  ComputeStrides(param->in_shape1_, param->in_strides1_, param->ndim_);
  ComputeStrides(param->out_shape_, param->out_strides_, param->ndim_);

  TileOneDimension(data0, tile_data0, 0, param->ndim_, param->in_shape0_, param->in_strides0_, param->out_strides_,
                   param->multiples0_);

  TileOneDimension(data1, tile_data1, 0, param->ndim_, param->in_shape1_, param->in_strides1_, param->out_strides_,
                   param->multiples1_);
}

void ElementMul(float *input0, float *input1, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = input0[i] * input1[i];
  }
}

void BroadcastMul(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementMul(tile_input0, tile_input1, output, element_size);
}

void ElementAdd(float *input0, float *input1, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = input0[i] + input1[i];
  }
}

void BroadcastAdd(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementAdd(tile_input0, tile_input1, output, element_size);
}

void ElementSub(float *input0, float *input1, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = input0[i] - input1[i];
  }
}

void BroadcastSub(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementSub(tile_input0, tile_input1, output, element_size);
}

// todo c=a/b,if(b==0)
void ElementDiv(float *input0, float *input1, float *output, int element_size) {
  for (int i = 0; i < element_size; i++) {
    output[i] = input0[i] / input1[i];
  }
}

void BroadcastDiv(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output, int element_size,
                  ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementDiv(tile_input0, tile_input1, output, element_size);
}

void ElementLogicalNot(float *input0, float *input1, float *output, int element_size) {
  int i;
  for (i = 0; i < element_size; i++) {
    output[i] = (float)((bool)input0[i] & (bool)input1[i]);
  }
}

void BroadcastLogicalNot(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                         int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementLogicalNot(tile_input0, tile_input1, output, element_size);
}

void ElementLogicalOr(float *input0, float *input1, float *output, int element_size) {
  int i;
  for (i = 0; i < element_size; i++) {
    output[i] = (float)((bool)input0[i] | (bool)input1[i]);
  }
}

void BroadcastLogicalOr(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                        int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementLogicalOr(tile_input0, tile_input1, output, element_size);
}

void ElementMaximum(float *input0, float *input1, float *output, int element_size) {
  int i;
  for (i = 0; i < element_size; i++) {
    output[i] = input0[i] > input1[i] ? input0[i] : input1[i];
  }
}

void BroadcastMaximum(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                        int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementMaximum(tile_input0, tile_input1, output, element_size);
}

void ElementMinimum(float *input0, float *input1, float *output, int element_size) {
  int i;
  for (i = 0; i < element_size; i++) {
    output[i] = input0[i] > input1[i] ? input1[i] : input0[i];
  }
}

void BroadcastMinimum(float *input0, float *input1, float *tile_input0, float *tile_input1, float *output,
                        int element_size, ArithmeticParameter *param) {
  TileDimensions(input0, input1, tile_input0, tile_input1, param);
  ElementMinimum(tile_input0, tile_input1, output, element_size);
}