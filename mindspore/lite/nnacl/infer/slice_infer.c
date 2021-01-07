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
  TensorC *output = outputs[0];
  SetDataTypeFormat(output, input);

  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }

  SliceParameter *param = (SliceParameter *)parameter;
  output->shape_size_ = input->shape_size_;

  size_t slice_begin_size = 0;
  size_t slice_size_size = 0;
  size_t slice_axes_size = 0;

  if (inputs_size == 5) {
    if (slice_begin_size == 0 && inputs[1]->data_ != NULL) {
      for (int i = 0; i < GetElementNum(inputs[1]); i++) {
        ShapePush(param->begin_, &slice_begin_size, ((int *)(inputs[1]->data_))[i]);
      }
    }
    if (slice_size_size == 0 && inputs[2]->data_ != NULL) {
      for (int i = 0; i < GetElementNum(inputs[2]); i++) {
        int end = ((int *)(inputs[2]->data_))[i];
        int size = end < 0 ? end : (end == INT32_MAX ? -1 : end - param->begin_[i]);
        ShapePush(param->size_, &slice_size_size, size);
      }
    }
    if (slice_axes_size == 0 && inputs[3]->data_ != NULL) {
      for (int i = 0; i < GetElementNum(inputs[3]); i++) {
        ShapePush(param->axis_, &slice_axes_size, ((int *)(inputs[3]->data_))[i]);
      }
    }
  }

  if (slice_begin_size != param->param_length_ || slice_size_size != param->param_length_ ||
      slice_axes_size != param->param_length_) {
    return NNACL_INFER_INVALID;
  }

  int begin[MAX_SHAPE_SIZE];
  int size[MAX_SHAPE_SIZE];
  for (size_t i = 0; i < param->param_length_; i++) {
    begin[i] = 0;
    size[i] = -1;
  }

  for (size_t i = 0; i < param->param_length_; ++i) {
    begin[param->axis_[i]] = param->begin_[i];
    size[param->axis_[i]] = param->size_[i];
  }

  /* set output shape information */
  for (size_t i = 0; i < param->param_length_; ++i) {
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

    output->shape_[i] = size[i] < 0 ? input->shape_[i] - begin[i] : size[i];
  }
  return NNACL_OK;
}
