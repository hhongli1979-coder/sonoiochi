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

#include "nnacl/infer/one_hot_infer.h"
#include "nnacl/infer/infer_register.h"

int OneHotInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                     OpParameter *parameter) {
  int ret = CheckAugmentNull(inputs, inputs_size, outputs, outputs_size, parameter);
  if (ret != NNACL_OK) {
    return ret;
  }
  if (inputs_size != 4 && inputs_size != 3) {
    return NNACL_INPUT_TENSOR_ERROR;
  }

  const TensorC *indices = inputs[0];
  const TensorC *depth = inputs[1];
  const TensorC *values = inputs[2];
  TensorC *output = outputs[0];

  if (indices->shape_size_ >= MAX_SHAPE_SIZE) {
    return NNACL_INPUT_TENSOR_ERROR;
  }

  if (!InferFlag(inputs, inputs_size)) {
    return NNACL_INFER_INVALID;
  }

  SetDataTypeFormat(output, values);

  if (depth->data_ == NULL) {
    return NNACL_INFER_INVALID;  // depth is not available yet, skip infer.
  }
  int a_depth = *(int *)(depth->data_);

  OneHotParameter *param = (OneHotParameter *)parameter;
  int axis = param->axis_;
  int input_rank = (int)(indices->shape_size_);
  if (axis < 0) {
    axis += (input_rank + 1);
  }

  ShapeSet(output->shape_, &(output->shape_size_), indices->shape_, indices->shape_size_);

  ret = ShapeInsert(output->shape_, &output->shape_size_, axis, a_depth);
  if (ret == NNACL_ERR) {
    return NNACL_ERR;
  }

  return NNACL_OK;
}

REG_INFER(OneHot, PrimType_OneHot, OneHotInferShape)
