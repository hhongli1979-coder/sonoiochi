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

#ifndef MINDSPORE_NNACL_UNSORTED_SEGMENT_PROD_BASE_H_
#define MINDSPORE_NNACL_UNSORTED_SEGMENT_PROD_BASE_H_

#include "nnacl/op_base.h"

#ifdef __cplusplus
extern "C" {
#endif
#define UnsortedSegmentProd(type, type1, input, unit_num, input_dim1, indices, output, output_dim0, output_dim1) \
  UnsortedSegmentProd_##type##_##type1(input, unit_num, input_dim1, indices, output, output_dim0, output_dim1)
int UnsortedSegmentProd_bool_int32_t(const bool *input, int unit_num, int input_dim1, const int32_t *indices,
                                     bool *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int8_t_int32_t(const int8_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                       int8_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int16_t_int32_t(const int16_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                        int16_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int32_t_int32_t(const int32_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                        int32_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int64_t_int32_t(const int64_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                        int64_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint8_t_int32_t(const uint8_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                        uint8_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint16_t_int32_t(const uint16_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                         uint16_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint32_t_int32_t(const uint32_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                         uint32_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint64_t_int32_t(const uint64_t *input, int unit_num, int input_dim1, const int32_t *indices,
                                         uint64_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_float_int32_t(const float *input, int unit_num, int input_dim1, const int32_t *indices,
                                      float *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_double_int32_t(const double *input, int unit_num, int input_dim1, const int32_t *indices,
                                       double *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_bool_int64_t(const bool *input, int unit_num, int input_dim1, const int64_t *indices,
                                     bool *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int8_t_int64_t(const int8_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                       int8_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int16_t_int64_t(const int16_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                        int16_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int32_t_int64_t(const int32_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                        int32_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_int64_t_int64_t(const int64_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                        int64_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint8_t_int64_t(const uint8_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                        uint8_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint16_t_int64_t(const uint16_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                         uint16_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint32_t_int64_t(const uint32_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                         uint32_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_uint64_t_int64_t(const uint64_t *input, int unit_num, int input_dim1, const int64_t *indices,
                                         uint64_t *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_float_int64_t(const float *input, int unit_num, int input_dim1, const int64_t *indices,
                                      float *output, int output_dim0, int output_dim1);
int UnsortedSegmentProd_double_int64_t(const double *input, int unit_num, int input_dim1, const int64_t *indices,
                                       double *output, int output_dim0, int output_dim1);
#ifdef __cplusplus
}
#endif
#endif  //  MINDSPORE_NNACL_UNSORTED_SEGMENT_PROD_BASE_H_
