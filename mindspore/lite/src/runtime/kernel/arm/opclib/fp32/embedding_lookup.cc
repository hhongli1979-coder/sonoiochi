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

#include "src/runtime/kernel/arm/opclib/fp32/embedding_lookup.h"
#include <string.h>
#include "include/errorcode.h"
#include "src/runtime/kernel/arm/opclib/errorcode.h"
#include "mindspore/core/utils/log_adapter.h"


int CopyData(float *input_data, int *ids, float *output_data, int num, EmbeddingLookupParameter *parameter) {
  if (ids[num] >= parameter->layer_num_ || ids[num] < 0) {
    MS_LOG(ERROR) << "Embedding lookup index out of range";
    return OPCLIB_ERRCODE_INDEX_OUT_OF_RANGE;
  }
  float *out_data = output_data + num * parameter->layer_size_;
  float *in_data = input_data + ids[num] * parameter->layer_size_;
  memcpy(out_data, in_data, sizeof(float) * parameter->layer_size_);
  return OPCLIB_OK;
}

int EmbeddingLookup(float *input_data, int *ids, float *output_data, EmbeddingLookupParameter *parameter, int task_id) {
  for (size_t i = task_id; i < parameter->ids_size_; i += parameter->thread_num) {
    int ret = CopyData(input_data, ids, output_data, i, parameter);
    if (ret != OPCLIB_OK) {
      return ret;
    }
  }
  return OPCLIB_OK;
}