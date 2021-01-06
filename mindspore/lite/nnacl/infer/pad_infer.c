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

#include "nnacl/infer/pad_infer.h"

int PadInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                  OpParameter *parameter) {
  int check_ret = CheckAugmentNull(inputs, inputs_size, outputs, outputs_size, parameter);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }
  const TensorC *input = inputs[0];
  TensorC *output = outputs[0];
  SetDataTypeFormat(output, input);
  PadParameter *param = (PadParameter *)parameter;
  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }

  int paddings[MAX_SHAPE_SIZE * 2];
  size_t paddings_size = 0;
  if (inputs_size == 1) {
    ShapeSet(paddings, &paddings_size, param->paddings_, param->padding_length);
  } else {
    // mirror pad
    const TensorC *paddings_tensor = inputs[1];
    int rank = (int)(inputs[0]->shape_size_);
    if (GetElementNum(paddings_tensor) != 2 * rank) {
      return NNACL_ERR;
    }
    int *paddings_data = (int *)(paddings_tensor->data_);
    if (paddings_data == NULL) {
      return NNACL_ERR;
    }
    paddings_size = 0;
    for (size_t i = 0; i < rank; ++i) {
      ShapePush(paddings, &paddings_size, paddings_data[i * 2]);
      ShapePush(paddings, &paddings_size, paddings_data[i * 2 + 1]);
    }
  }

  int output_shape[MAX_SHAPE_SIZE];
  size_t output_shape_size = 0;
  if (input->shape_size_ > 4) return NNACL_ERR;
  for (size_t i = 0; i < input->shape_size_; i++) {
    int paddings_index = i;
    int shape = input->shape_[i] + paddings[2 * paddings_index] + paddings[2 * paddings_index + 1];
    ShapePush(output_shape, &output_shape_size, shape);
  }

  SetShapeArray(output, output_shape, output_shape_size);
  return NNACL_OK;
}
