/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use tensor file except in compliance with the License.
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
#include "nnacl/infer/common_infer.h"

int SetShapeTensor(const TensorC *src, TensorC *dst) {
  for (size_t i = 0; i < src->shape_size_; i++) {
    dst->shape_[i] = src->shape_[i];
  }
  dst->shape_size_ = src->shape_size_;
  return NNACL_OK;
}

int SetShapeArray(TensorC *a, int *b, size_t b_size) {
  for (size_t i = 0; i < b_size; i++) {
    a->shape_[i] = b[i];
  }
  a->shape_size_ = b_size;
  return NNACL_OK;
}

void SetDataTypeFormat(const TensorC *src, TensorC *dst) {
  dst->format_ = src->format_;
  dst->data_type_ = src->data_type_;
}

int GetBatch(const TensorC *tensor) {
  //if (tensor->shape_size_ != 4 && tensor->shape_size_ != 2) {
  if (tensor->shape_size_ != 4 && tensor->shape_size_ != 2) {
    //MS_LOG(ERROR) << "Unsupported tensor shape: " << tensor->shape().size();
    //return RET_ERROR;
    return -1;
  }
  //switch (tensor->format_) {
  switch (tensor->format_) {
    case Format_NHWC:
    case Format_NHWC4:
    case Format_NCHW:
    case Format_NC4HW4:
    case Format_KCHW:
    case Format_KHWC:
    case Format_NC:
    case Format_NC4:
      return tensor->shape_[0];
    case Format_HWCK:
    case Format_CHWK:
      return tensor->shape_[3];
    case Format_HWKC:
      return tensor->shape_[2];
    case Format_CKHW:
      return tensor->shape_[1];
    default:
      return -1;
      //MS_LOG(ERROR) << "Unsupported format: " << EnumNameFormat(tensor->format_);
      //return RET_ERROR;
  }
}
int GetHeight(const TensorC *tensor) {
  if (tensor->shape_size_ != 4 && tensor->shape_size_ != 2) {
    //MS_LOG(ERROR) << "Unsupported tensor shape: " << tensor->shape().size();
    //return RET_ERROR;
    return -1;
  }
  switch (tensor->format_) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_CKHW:
      return tensor->shape_[2];
    case Format_NHWC:
    case Format_NHWC4:
    case Format_NC4HW4:
    case Format_KHWC:
    case Format_CHWK:
      return tensor->shape_[1];
    case Format_HWCK:
    case Format_HWKC:
    case Format_HW:
    case Format_HW4:
      return tensor->shape_[0];
    default:
      //MS_LOG(ERROR) << "Unsupported format: " << EnumNameFormat(tensor->format_);
      //return RET_ERROR;
      return -1;
  }
}
int GetWidth(const TensorC *tensor) {
  if (tensor->shape_size_ != 4 && tensor->shape_size_ != 2) {
    //MS_LOG(ERROR) << "Unsupported tensor shape: " << tensor->shape().size();
    return -1;
  }
  switch (tensor->format_) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_CKHW:
      return tensor->shape_[3];
    case Format_KHWC:
    case Format_NHWC:
    case Format_NHWC4:
    case Format_NC4HW4:
    case Format_CHWK:
      return tensor->shape_[2];
    case Format_HWCK:
    case Format_HWKC:
    case Format_HW:
    case Format_HW4:
      return tensor->shape_[1];
    default:
      return -1;
  }
}
int GetChannel(const TensorC *tensor) {
  if (tensor->shape_size_ != 4 && tensor->shape_size_ != 2) {
    //MS_LOG(ERROR) << "Unsupported tensor shape: " << tensor->shape().size();
    return -1;
  }
  switch (tensor->format_) {
    case Format_NCHW:
    case Format_KCHW:
    case Format_NC:
    case Format_NC4:
      return tensor->shape_[1];
    case Format_HWCK:
      return tensor->shape_[2];
    case Format_HWKC:
    case Format_NHWC:
    case Format_NHWC4:
    case Format_NC4HW4:
    case Format_KHWC:
      return tensor->shape_[3];
    case Format_CKHW:
    case Format_CHWK:
      return tensor->shape_[0];
    default:
      return -1;
  }
}

int ShapeSet (const int *src_shape, size_t src_shape_size, int *dst_shape, size_t *dst_shape_size) {
  for (size_t i = 0; i < src_shape_size; i++) {
    dst_shape[i] = src_shape[i];
  }
  *dst_shape_size = src_shape_size;
  return NNACL_OK;
}

int ShapePush(int *shape, size_t *shape_size, int value) {
  shape[*shape_size] = value;
  *shape_size = *shape_size + 1;
  return NNACL_OK;
}

int ShapeErase(int *shape, size_t *shape_size, int index) {
  if(index < 0 && index >= *shape_size) {
    return NNACL_ERR;
  }
  for (int i = index; i < *shape_size - 1; i++) {
    shape[i] = shape[i + 1];
  }
  *shape_size = *shape_size - 1;
  return NNACL_OK;
}

int ShapeEqual(int *shape0, size_t shape0_size, int *shape1, size_t shape1_size) {
  if (shape0_size != shape1_size) return  0;
  for (int i = 0; i < shape0_size; i++) {
    if (shape0[i] != shape1[i]) return 0;
  }
  return 1;
}
