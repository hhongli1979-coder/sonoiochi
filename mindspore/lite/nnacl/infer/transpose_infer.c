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

#include "nnacl/infer/transpose_infer.h"

int TransposeInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                        OpParameter *parameter) {
  int check_ret = CheckAugmentNullSizeInputTwo(inputs, inputs_size, outputs, outputs_size, parameter, 1, 2, 1);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }
  const TensorC *input = inputs[0];
  TensorC *output = outputs[0];

  SetDataTypeFormat(output, input);
  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }

  const TensorC *perm_tensor = inputs[1];
  const int32_t *perm_data = (int32_t *)perm_tensor->data_;
  const size_t perms_num = (size_t)perm_tensor->shape_[0];
  int perm[MAX_SHAPE_SIZE];
  size_t perm_size = 0;
  for (size_t i = 0; i < perms_num; i++) {
    ShapePush(perm, &perm_size, perm_data[i]);
  }
  int out_shape[MAX_SHAPE_SIZE];
  size_t out_shape_size = perm_size;
  output->shape_size_ = perm_size;
  for (size_t i = 0; i < perm_size; ++i) {
    out_shape[i] = input->shape_[perm[i]];
  }
  SetShapeArray(output, out_shape, out_shape_size);
  return NNACL_OK;
}
