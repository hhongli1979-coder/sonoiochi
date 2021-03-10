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
#include "sparse_softmax_cross_entropy_with_logist.h"
#include <math.h>
#include "nnacl/errorcode.h"

int SparseSoftmaxCrossEntropyWithLogitsForwardCompute(const int *labels, const float *losses, float *output,
                                                      const SoftmaxCrossEntropyParameter *param) {
  float total_loss = 0;
  for (int i = 0; i < param->batch_size_; ++i) {
    if (labels[i] < 0) {
      return NNACL_ERR;
    }
    size_t label = labels[i];
    if (label > param->number_of_classes_) {
      return NNACL_ERR;
    } else {
      total_loss -= logf(losses[i * param->number_of_classes_ + label]);
    }
  }
  output[0] = total_loss / param->batch_size_;
  return NNACL_OK;
}

int SparseSoftmaxCrossEntropyWithLogitsGradCompute(const int *labels, const float *losses, float *grads,
                                                   const SoftmaxCrossEntropyParameter *param) {
  size_t row_start = 0;
  for (int i = 0; i < param->batch_size_; ++i) {
    if (labels[i] < 0) {
      return NNACL_ERR;
    }
    size_t label = labels[i];
    if (label > param->number_of_classes_) {
      return NNACL_ERR;
    } else {
      for (size_t j = 0; j < param->number_of_classes_; ++j) {
        size_t index = row_start + j;
        if (j == label) {
          grads[index] = (losses[index] - 1) / param->batch_size_;
        } else {
          grads[index] = losses[index] / param->batch_size_;
        }
      }
    }
    row_start += param->number_of_classes_;
  }
  return NNACL_OK;
}
