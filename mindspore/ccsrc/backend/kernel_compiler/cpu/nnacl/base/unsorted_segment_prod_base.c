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
#include "nnacl/base/unsorted_segment_prod_base.h"
#include "nnacl/errorcode.h"

#define UNSORTEDSEGMENTPROD(type, type1)                                                                          \
  int UnsortedSegmentProd_##type##_##type1(const type *input, int unit_num, int input_dim1, const type1 *indices, \
                                           type *output, int output_dim0, int output_dim1) {                      \
    NNACL_CHECK_NULL_RETURN_ERR(input);                                                                           \
    NNACL_CHECK_NULL_RETURN_ERR(indices);                                                                         \
    NNACL_CHECK_NULL_RETURN_ERR(output);                                                                          \
    if (input_dim1 == 0) {                                                                                        \
      return NNACL_ERR;                                                                                           \
    }                                                                                                             \
    for (int i = 0; i < unit_num; ++i) {                                                                          \
      int j = i / input_dim1;                                                                                     \
      int k = i % input_dim1;                                                                                     \
                                                                                                                  \
      type1 index = indices[j];                                                                                   \
      if (index < 0 || index >= output_dim0) {                                                                    \
        continue;                                                                                                 \
      }                                                                                                           \
      type1 output_index = index * output_dim1 + k;                                                               \
      output[output_index] *= input[i];                                                                           \
    }                                                                                                             \
    return NNACL_OK;                                                                                              \
  }

UNSORTEDSEGMENTPROD(bool, int32_t)
UNSORTEDSEGMENTPROD(int8_t, int32_t)
UNSORTEDSEGMENTPROD(int16_t, int32_t)
UNSORTEDSEGMENTPROD(int32_t, int32_t)
UNSORTEDSEGMENTPROD(int64_t, int32_t)
UNSORTEDSEGMENTPROD(uint8_t, int32_t)
UNSORTEDSEGMENTPROD(uint16_t, int32_t)
UNSORTEDSEGMENTPROD(uint32_t, int32_t)
UNSORTEDSEGMENTPROD(uint64_t, int32_t)
UNSORTEDSEGMENTPROD(float, int32_t)
UNSORTEDSEGMENTPROD(double, int32_t)
UNSORTEDSEGMENTPROD(bool, int64_t)
UNSORTEDSEGMENTPROD(int8_t, int64_t)
UNSORTEDSEGMENTPROD(int16_t, int64_t)
UNSORTEDSEGMENTPROD(int32_t, int64_t)
UNSORTEDSEGMENTPROD(int64_t, int64_t)
UNSORTEDSEGMENTPROD(uint8_t, int64_t)
UNSORTEDSEGMENTPROD(uint16_t, int64_t)
UNSORTEDSEGMENTPROD(uint32_t, int64_t)
UNSORTEDSEGMENTPROD(uint64_t, int64_t)
UNSORTEDSEGMENTPROD(float, int64_t)
UNSORTEDSEGMENTPROD(double, int64_t)
