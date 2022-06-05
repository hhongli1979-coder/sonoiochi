/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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
#include <stdio.h>
#include "nnacl/base/gather_base.h"

int Gather(const void *input, int64_t outer_size, int64_t byte_inner_size, int64_t limit, const int *indices,
           int64_t index_num, void *output, int64_t byte_out_stride) {
  if (input == NULL || output == NULL || indices == NULL) {
    return NNACL_NULL_PTR;
  }
  const int8_t *int8_in = (int8_t *)input;
  int8_t *int8_out = (int8_t *)output;
  int64_t in_stride = byte_inner_size * limit;
  for (int64_t m = 0; m < outer_size; ++m) {
    int8_t *int8_out_m = int8_out;
    for (int64_t i = 0; i < index_num; ++i) {
      int index = indices[i];
      index = index < 0 ? index + limit : index;
      if (index < 0 || index >= limit) {
        memset(int8_out_m, 0, byte_inner_size);
      } else {
        memcpy(int8_out_m, int8_in + index * byte_inner_size, byte_inner_size);
      }
      int8_out_m += byte_inner_size;
    }
    int8_in += in_stride;
    int8_out += byte_out_stride;
  }
  return NNACL_OK;
}

void GatherOptBody(const int8_t *in, int8_t *out, const int32_t *index, int64_t limit, int64_t byte_inner,
                   int64_t begin, int64_t end) {
  for (; begin < end; ++begin) {
    int32_t cur_index = index[begin];
    cur_index = (cur_index < 0 ? (int32_t)(cur_index + limit) : cur_index);
    if (cur_index < 0 || cur_index >= limit) {
      memset(out, 0, byte_inner);
    } else {
      memcpy(out, in + cur_index * byte_inner, byte_inner);
    }
    out += byte_inner;
  }
}

int GatherOpt(const void *input, void *output, const int32_t *index, int64_t index_num, int64_t limit,
              int64_t byte_inner, const GatherBlockBoundary *block_info) {
  const int8_t *int8_in = (int8_t *)input;
  MS_CHECK_TRUE_RET(int8_in != NULL, NNACL_NULL_PTR);
  int8_t *int8_out = (int8_t *)output;
  MS_CHECK_TRUE_RET(int8_out != NULL, NNACL_NULL_PTR);
  int64_t begin_batch = block_info->begin_batch_;
  int64_t begin_index = block_info->begin_index_;
  int64_t end_batch = block_info->end_batch_;
  int64_t end_index = block_info->end_index_;
  int64_t byte_in_stride = limit * byte_inner;
  int8_in += begin_batch * byte_in_stride;
  int8_out += (begin_batch * index_num + begin_index) * byte_inner;
  if (begin_batch == end_batch) {
    GatherOptBody(int8_in, int8_out, index, limit, byte_inner, begin_index, end_index);
    return NNACL_OK;
  }
  GatherOptBody(int8_in, int8_out, index, limit, byte_inner, begin_index, index_num);
  int8_in += byte_in_stride;
  int8_out += (index_num - begin_index) * byte_inner;
  ++begin_batch;
  int64_t byte_out_stride = index_num * byte_inner;
  for (; begin_batch < end_batch; ++begin_batch) {
    GatherOptBody(int8_in, int8_out, index, limit, byte_inner, 0, index_num);
    int8_in += byte_in_stride;
    int8_out += byte_out_stride;
  }
  GatherOptBody(int8_in, int8_out, index, limit, byte_inner, 0, end_index);
  return NNACL_OK;
}
