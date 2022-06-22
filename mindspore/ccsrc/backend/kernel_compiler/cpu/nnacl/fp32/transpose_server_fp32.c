#ifdef SERVER_INFERENCE
/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "nnacl/fp32/transpose_server_fp32.h"

#define JUDGEPART(NUM)                         \
  if (dim_start##NUM == overflow_point##NUM) { \
    dim_start##NUM = 0;                        \
  } else {                                     \
    ++dim_start##NUM;                          \
    in_offset += stride##NUM;                  \
    continue;                                  \
  }

#define JUDGEPART2(NUM)                        \
  if (dim_start##NUM == overflow_point##NUM) { \
    dim_start##NUM = 0;                        \
  } else {                                     \
    ++dim_start##NUM;                          \
    in_offset += stride##NUM;                  \
    in_offset1 += stride##NUM;                 \
    continue;                                  \
  }

void DoTransposeServerDim3(const float *in_data, float *out_data, const int64_t *overflow_points,
                           const int64_t *strides, const TransposeBlockBoundaryInfo *boundary_info) {
  out_data += boundary_info->out_start_offset;
  int64_t size0 = boundary_info->size;
  int64_t size1 = boundary_info->size1;
  int64_t in_offset = boundary_info->in_start_offset;
  int64_t dim_start1 = boundary_info->start_dim[1];
  int64_t dim_start2 = boundary_info->start_dim[2];
  int64_t overflow_point1 = overflow_points[1];
  int64_t overflow_point2 = overflow_points[2];
  int64_t stride0 = strides[0];
  int64_t stride1 = strides[1];
  int64_t stride2 = strides[2];
  if (size1 == 0) {
    for (int64_t i = 0; i < size0; ++i) {
      out_data[i] = in_data[in_offset];
      JUDGEPART(2)
      JUDGEPART(1)
      in_offset += stride0;
    }
    return;
  }
  int64_t in_offset1 = boundary_info->in_start_offset1;
  float *out_data1 = out_data + size0;
  int64_t size = size0 <= size1 ? size0 : size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    out_data1[i] = in_data[in_offset1];
    JUDGEPART2(2)
    JUDGEPART2(1)
    in_offset += stride0;
    in_offset1 += stride0;
  }
  out_data = size0 <= size1 ? out_data1 + size : out_data + size;
  in_offset = size0 <= size1 ? in_offset1 : in_offset;
  size = size0 <= size1 ? size1 - size0 : size0 - size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    JUDGEPART(2)
    JUDGEPART(1)
    in_offset += stride0;
  }
}

void DoTransposeServerDim4(const float *in_data, float *out_data, const int64_t *overflow_points,
                           const int64_t *strides, const TransposeBlockBoundaryInfo *boundary_info) {
  out_data += boundary_info->out_start_offset;
  int64_t size0 = boundary_info->size;
  int64_t size1 = boundary_info->size1;
  int64_t in_offset = boundary_info->in_start_offset;
  int64_t dim_start1 = boundary_info->start_dim[1];
  int64_t dim_start2 = boundary_info->start_dim[2];
  int64_t dim_start3 = boundary_info->start_dim[3];
  int64_t overflow_point1 = overflow_points[1];
  int64_t overflow_point2 = overflow_points[2];
  int64_t overflow_point3 = overflow_points[3];
  int64_t stride0 = strides[0];
  int64_t stride1 = strides[1];
  int64_t stride2 = strides[2];
  int64_t stride3 = strides[3];
  if (size1 == 0) {
    for (int64_t i = 0; i < size0; ++i) {
      out_data[i] = in_data[in_offset];
      JUDGEPART(3)
      JUDGEPART(2)
      JUDGEPART(1)
      in_offset += stride0;
    }
    return;
  }
  int64_t in_offset1 = boundary_info->in_start_offset1;
  float *out_data1 = out_data + size0;
  int64_t size = size0 <= size1 ? size0 : size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    out_data1[i] = in_data[in_offset1];
    JUDGEPART2(3)
    JUDGEPART2(2)
    JUDGEPART2(1)
    in_offset += stride0;
    in_offset1 += stride0;
  }
  out_data = size0 <= size1 ? out_data1 + size : out_data + size;
  in_offset = size0 <= size1 ? in_offset1 : in_offset;
  size = size0 <= size1 ? size1 - size0 : size0 - size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    JUDGEPART(3)
    JUDGEPART(2)
    JUDGEPART(1)
    in_offset += stride0;
  }
}

void DoTransposeServerDim5(const float *in_data, float *out_data, const int64_t *overflow_points,
                           const int64_t *strides, const TransposeBlockBoundaryInfo *boundary_info) {
  out_data += boundary_info->out_start_offset;
  int64_t size0 = boundary_info->size;
  int64_t size1 = boundary_info->size1;
  int64_t in_offset = boundary_info->in_start_offset;
  int64_t dim_start1 = boundary_info->start_dim[1];
  int64_t dim_start2 = boundary_info->start_dim[2];
  int64_t dim_start3 = boundary_info->start_dim[3];
  int64_t dim_start4 = boundary_info->start_dim[4];
  int64_t overflow_point1 = overflow_points[1];
  int64_t overflow_point2 = overflow_points[2];
  int64_t overflow_point3 = overflow_points[3];
  int64_t overflow_point4 = overflow_points[4];
  int64_t stride0 = strides[0];
  int64_t stride1 = strides[1];
  int64_t stride2 = strides[2];
  int64_t stride3 = strides[3];
  int64_t stride4 = strides[4];
  if (size1 == 0) {
    for (int64_t i = 0; i < size0; ++i) {
      out_data[i] = in_data[in_offset];
      JUDGEPART(4)
      JUDGEPART(3)
      JUDGEPART(2)
      JUDGEPART(1)
      in_offset += stride0;
    }
    return;
  }
  int64_t in_offset1 = boundary_info->in_start_offset1;
  float *out_data1 = out_data + size0;
  int64_t size = size0 <= size1 ? size0 : size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    out_data1[i] = in_data[in_offset1];
    JUDGEPART2(4)
    JUDGEPART2(3)
    JUDGEPART2(2)
    JUDGEPART2(1)
    in_offset += stride0;
    in_offset1 += stride0;
  }
  out_data = size0 <= size1 ? out_data1 + size : out_data + size;
  in_offset = size0 <= size1 ? in_offset1 : in_offset;
  size = size0 <= size1 ? size1 - size0 : size0 - size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    JUDGEPART(4)
    JUDGEPART(3)
    JUDGEPART(2)
    JUDGEPART(1)
    in_offset += stride0;
  }
}

void DoTransposeServerDim6(const float *in_data, float *out_data, const int64_t *overflow_points,
                           const int64_t *strides, const TransposeBlockBoundaryInfo *boundary_info) {
  out_data += boundary_info->out_start_offset;
  int64_t size0 = boundary_info->size;
  int64_t size1 = boundary_info->size1;
  int64_t in_offset = boundary_info->in_start_offset;
  int64_t dim_start1 = boundary_info->start_dim[1];
  int64_t dim_start2 = boundary_info->start_dim[2];
  int64_t dim_start3 = boundary_info->start_dim[3];
  int64_t dim_start4 = boundary_info->start_dim[4];
  int64_t dim_start5 = boundary_info->start_dim[5];
  int64_t overflow_point1 = overflow_points[1];
  int64_t overflow_point2 = overflow_points[2];
  int64_t overflow_point3 = overflow_points[3];
  int64_t overflow_point4 = overflow_points[4];
  int64_t overflow_point5 = overflow_points[5];
  int64_t stride0 = strides[0];
  int64_t stride1 = strides[1];
  int64_t stride2 = strides[2];
  int64_t stride3 = strides[3];
  int64_t stride4 = strides[4];
  int64_t stride5 = strides[5];
  if (size1 == 0) {
    for (int64_t i = 0; i < size0; ++i) {
      out_data[i] = in_data[in_offset];
      JUDGEPART(5)
      JUDGEPART(4)
      JUDGEPART(3)
      JUDGEPART(2)
      JUDGEPART(1)
      in_offset += stride0;
    }
    return;
  }
  int64_t in_offset1 = boundary_info->in_start_offset1;
  float *out_data1 = out_data + size0;
  int64_t size = size0 <= size1 ? size0 : size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    out_data1[i] = in_data[in_offset1];
    JUDGEPART2(5)
    JUDGEPART2(4)
    JUDGEPART2(3)
    JUDGEPART2(2)
    JUDGEPART2(1)
    in_offset += stride0;
    in_offset1 += stride0;
  }
  out_data = size0 <= size1 ? out_data1 + size : out_data + size;
  in_offset = size0 <= size1 ? in_offset1 : in_offset;
  size = size0 <= size1 ? size1 - size0 : size0 - size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    JUDGEPART(5)
    JUDGEPART(4)
    JUDGEPART(3)
    JUDGEPART(2)
    JUDGEPART(1)
    in_offset += stride0;
  }
}

void DoTransposeServer(const float *in_data, float *out_data, const int64_t *overflow_points, const int64_t *strides,
                       int axis_num, const TransposeBlockBoundaryInfo *boundary_info) {
  if (axis_num == DIMENSION_3D) {
    DoTransposeServerDim3(in_data, out_data, overflow_points, strides, boundary_info);
    return;
  } else if (axis_num == DIMENSION_4D) {
    DoTransposeServerDim4(in_data, out_data, overflow_points, strides, boundary_info);
    return;
  } else if (axis_num == DIMENSION_5D) {
    DoTransposeServerDim5(in_data, out_data, overflow_points, strides, boundary_info);
    return;
  } else if (axis_num == DIMENSION_6D) {
    DoTransposeServerDim6(in_data, out_data, overflow_points, strides, boundary_info);
    return;
  }
  out_data += boundary_info->out_start_offset;
  int64_t size0 = boundary_info->size;
  int64_t size1 = boundary_info->size1;
  int64_t in_offset = boundary_info->in_start_offset;
  int64_t dim_info[MAX_TRANSPOSE_DIM_SIZE] = {};
  for (int i = 0; i < axis_num; ++i) {
    dim_info[i] = boundary_info->start_dim[i];
  }
  if (size1 == 0) {
    for (int64_t i = 0; i < size0; ++i) {
      out_data[i] = in_data[in_offset];
      int j = axis_num - 1;
      while (dim_info[j] == overflow_points[j]) {
        dim_info[j] = 0;
        --j;
      }
      ++dim_info[j];
      in_offset += strides[j];
    }
    return;
  }
  int64_t in_offset1 = boundary_info->in_start_offset1;
  float *out_data1 = out_data + size0;
  int64_t size = size0 <= size1 ? size0 : size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    out_data1[i] = in_data[in_offset1];
    int j = axis_num - 1;
    while (dim_info[j] == overflow_points[j]) {
      dim_info[j] = 0;
      --j;
    }
    ++dim_info[j];
    in_offset += strides[j];
    in_offset1 += strides[j];
  }
  out_data = size0 <= size1 ? out_data1 + size : out_data + size;
  in_offset = size0 <= size1 ? in_offset1 : in_offset;
  size = size0 <= size1 ? size1 - size0 : size0 - size1;
  for (int64_t i = 0; i < size; ++i) {
    out_data[i] = in_data[in_offset];
    int j = axis_num - 1;
    while (dim_info[j] == overflow_points[j]) {
      dim_info[j] = 0;
      --j;
    }
    ++dim_info[j];
    in_offset += strides[j];
  }
}
#endif
