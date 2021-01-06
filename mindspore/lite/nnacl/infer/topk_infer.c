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

#include "nnacl/infer/topk_infer.h"

int TopKInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                   OpParameter *parameter) {
  int check_ret = CheckAugmentNullSizeInputTwo(inputs, inputs_size, outputs, outputs_size, parameter, 1, 2, 2);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }
  const TensorC *input = inputs[0];
  if (input->shape_size_ == 4 && input->format_ != Format_NHWC) {
    return NNACL_ERR;
  }
  TensorC *output0 = outputs[0];
  TensorC *output1 = outputs[1];
  SetDataTypeFormat(output0, input);
  output1->data_type_ = kNumberTypeInt32;
  output1->format_ = input->format_;
  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }
  int out_shape[MAX_SHAPE_SIZE];
  size_t out_shape_size = 0;
  ShapeSet(out_shape, &out_shape_size, input->shape_, input->shape_size_);
  TopkParameter *param = (TopkParameter *)parameter;
  if (inputs_size == 1) {
    out_shape[out_shape_size - 1] = param->k_;
  } else if (inputs_size == 2) {
    if (inputs[1]->data_ == NULL) {
      return NNACL_INFER_INVALID;
    } else {
      int *data = (int32_t *)(inputs[1]->data_);
      out_shape[out_shape_size - 1] = *data;
    }
  }
  if (inputs_size == 2 && inputs[1]->data_ != NULL) {
    out_shape[out_shape_size - 1] = ((int *)(inputs[1]->data_))[0];
  }
  SetShapeArray(output0, out_shape, out_shape_size);
  SetShapeArray(output1, out_shape, out_shape_size);
  return NNACL_OK;
}
