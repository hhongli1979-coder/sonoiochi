/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "nnacl/infer/grid_sample_3d.h"
#include "nnacl/infer/infer_register.h"

int GridSample3DInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                           OpParameter *parameter) {
  const TensorC* input_x = inputs[0];
  const TensorC* grid = inputs[1];
  TensorC *output0 = outputs[0];
  SetDataTypeFormat(output0, input_x);
  const size_t kFive = 5;
  if (input_x->shape_size_ != kFive) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (grid->shape_size_ != kFive) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (input_x->shape_[0] != grid->shape_[0]) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (grid->shape_[4] != 3) {
    return NNACL_INPUT_TENSOR_ERROR;
  }

  output0->shape_size_ = input_x->shape_size_;
  output0->shape_[0] = input_x->shape_[0];
  output0->shape_[1] = input_x->shape_[1];
  output0->shape_[2] = grid->shape_[1];
  output0->shape_[3] = grid->shape_[2];
  output0->shape_[4] = grid->shape_[3];

  return NNACL_OK;
}

REG_INFER(GridSample3D, PrimType_GridSampler3D, GridSample3DInferShape)
