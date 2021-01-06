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

#include "nnacl/infer/split_infer.h"

int SplitInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                    OpParameter *parameter) {
  int check_ret = CheckAugmentNull(inputs, inputs_size, outputs, outputs_size, parameter);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }
  const TensorC *input = inputs[0];
  if (inputs_size < 1) {
    return NNACL_ERR;
  }
  if (outputs_size == 0) {
    return NNACL_ERR;
  }
  for (size_t i = 0; i < outputs_size; i++) {
    SetDataTypeFormat(outputs[i], input);
  }

  SplitParameter *param = (SplitParameter *)parameter;
  int size_split[MAX_SHAPE_SIZE];
  size_t size_split_num = 0;

  for (size_t i = 0; i < param->num_split_; ++i) {
    ShapePush(size_split, &size_split_num, param->split_sizes_[i]);
  }

  size_t num_split_ = param->num_split_ == 0 ? (int)(outputs_size) : param->num_split_;
  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }

  size_t split_dim = param->split_dim_ < 0 ? input->shape_size_ + param->split_dim_ : param->split_dim_;
  if (split_dim > input->shape_size_) {
    return NNACL_ERR;
  }
  if ((int)(outputs_size) != num_split_) {
    return NNACL_ERR;
  }
  if (size_split_num == 0) {
    if (input->shape_[split_dim] % num_split_ != 0) {
      return NNACL_ERR;
    }
    for (int i = 0; i < num_split_; ++i) {
      size_split[i] = (input->shape_[split_dim] / num_split_);
      size_split_num++;
    }
  }
  for (int i = 0; i < num_split_; ++i) {
    int output_shape[MAX_SHAPE_SIZE];
    size_t output_shape_size = 0;
    ShapeSet(output_shape, &output_shape_size, input->shape_, input->shape_size_);
    int split_dim_i = input->shape_[split_dim];
    // support split size is -1 in the end.
    if (i == num_split_ - 1 && size_split[i] == -1) {
      for (size_t j = 0; j < size_split_num - 1; ++j) {
        split_dim_i -= size_split[j];
      }
      size_split[i] = split_dim_i;
    } else {
      split_dim_i = size_split[i];
    }
    output_shape[split_dim] = split_dim_i;
    SetShapeArray(outputs[i], output_shape, output_shape_size);
    SetDataTypeFormat(outputs[i], input);
  }
  return NNACL_OK;
}
