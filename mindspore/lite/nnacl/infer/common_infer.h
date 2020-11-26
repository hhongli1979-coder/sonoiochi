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

#include <stddef.h>
#include "nnacl/errorcode.h"
#include "nnacl/op_base.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_SHAPE_SIZE 8

typedef struct TensorC {
  //enum Category {
  //  CONST_TENSOR,  // weight tensor
  //  CONST_SCALAR,  // weight scalar
  //  VAR            // activation tensor
  //};
  void *data_;
  int data_type_;
  int format_;
  int shape_[MAX_SHAPE_SIZE];
  size_t shape_size_;
  int elements_num_;
} TensorC;

enum NNACLPadMode {
  PadMode_NOTSET = 0,
  PadMode_SAME_UPPER = 1,
  PadMode_VALID = 2,
  PadMode_CAFFE = 4,
  PadMode_SAME_LOWER = 5,
};

enum NNACLFormat {
  Format_NCHW = 0,
  Format_NHWC = 1,
  Format_NHWC4 = 2,
  Format_HWKC = 3,
  Format_HWCK = 4,
  Format_KCHW = 5,
  Format_CKHW = 6,
  Format_KHWC = 7,
  Format_CHWK = 8,
  Format_HW = 9,
  Format_HW4 = 10,
  Format_NC = 11,
  Format_NC4 = 12,
  Format_NC4HW4 = 100,
  Format_NUM_OF_FORMAT = 101,
  Format_MIN = Format_NCHW,
  Format_MAX = Format_NUM_OF_FORMAT
};

int GetBatch(const TensorC *tensor);
int GetHeight(const TensorC *tensor);
int GetWidth(const TensorC *tensor);
int GetChannel(const TensorC *tensor);

void SetDataTypeFormat(const TensorC *src, TensorC *dst);
int SetShapeTensor(const TensorC *src, TensorC *dst);
int SetShapeArray(TensorC *a, int *b, size_t b_size);
int ShapeSet(const int *src_shape, size_t src_shape_size, int *dst_shape, size_t *dst_shape_size);
int ShapePush(int *shape, size_t *shape_size, int value);
int ShapeErase(int *shape, size_t *shape_size, int index);
int ShapeEqual(int *shape0, size_t shape0_size, int *shape1, size_t shape1_size);

#ifdef __cplusplus
}
#endif