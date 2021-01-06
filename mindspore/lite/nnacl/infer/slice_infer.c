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

#include "nnacl/infer/slice_infer.h"

int SliceInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                    OpParameter *parameter) {
  if (inputs_size < 1 || outputs_size != 1) {
    return NNACL_PARAM_INVALID;
  }
  const TensorC *input = inputs[0];
  SliceParameter *param = (SliceParameter *)parameter;
  SetDataTypeFormat(outputs[0], input);
  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }
  int32_t *slice_begin = param->begin_;
  size_t slice_begin_size = param->begin_size_;
  int32_t *slice_size = param->size_;
  size_t slice_size_size = param->size_size_;
  int32_t *slice_axes = param->axis_;
  size_t slice_axes_size = param->axis_size_;
  outputs[0]->shape_size_ = input->shape_size_;
  if (inputs_size == 5) {
    if (slice_begin_size == 0 && inputs[1]->data_ != NULL) {
      for (int i = 0; i < GetElementNum(inputs[1]); i++) {
        ShapePush(slice_begin, &slice_begin_size, ((int *)(inputs[1]->data_))[i]);
      }
    }
    if (slice_size_size == 0 && inputs[2]->data_ != NULL) {
      for (int i = 0; i < GetElementNum(inputs[2]); i++) {
        int end = ((int *)(inputs[2]->data_))[i];
        int size = end < 0 ? end : (end == INT32_MAX ? -1 : end - slice_begin[i]);
        ShapePush(slice_size, &slice_size_size, size);
      }
    }
    if (slice_axes_size == 0 && inputs[3]->data_ != NULL) {
      for (int i = 0; i < GetElementNum(inputs[3]); i++) {
        ShapePush(slice_axes, &slice_axes_size, ((int *)(inputs[3]->data_))[i]);
      }
    }
  }
  if (slice_begin_size == 0 || slice_size_size == 0 || slice_axes_size == 0) {
    return NNACL_INFER_INVALID;
  }
  int begin[MAX_SHAPE_SIZE];
  // begin[0] = input->shape_size_;
  // size_t begin_num_ = 0;
  int size[MAX_SHAPE_SIZE];
  size_t size_num = input->shape_size_;
  for (size_t i = 0; i < size_num; i++) {
    begin[i] = 0;
    size[i] = -1;
  }

  for (size_t i = 0; i < slice_axes_size; ++i) {
    begin[slice_axes[i]] = slice_begin[i];
    size[slice_axes[i]] = slice_size[i];
  }
  for (size_t i = 0; i < input->shape_size_; ++i) {
    if (size[i] < 0 && size[i] != -1) {
      return NNACL_PARAM_INVALID;
    }
    if (begin[i] < 0) {
      return NNACL_PARAM_INVALID;
    }
    if (input->shape_[i] <= begin[i]) {
      return NNACL_PARAM_INVALID;
    }
    if (size[i] > (input->shape_[i] - begin[i])) {
      return NNACL_PARAM_INVALID;
    }

    outputs[0]->shape_[i] = size[i] < 0 ? input->shape_[i] - begin[i] : size[i];
  }
  return NNACL_OK;
}
