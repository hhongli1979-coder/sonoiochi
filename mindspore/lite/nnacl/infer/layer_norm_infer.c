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

#include "nnacl/infer/layer_norm_infer.h"

int LayerNormInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                        OpParameter *parameter) {
  const TensorC *input = inputs[0];
  TensorC *output = outputs[0];
  SetDataTypeFormat(output, input);
  LayerNormParameter *param = (LayerNormParameter *)parameter;
  if (!param->op_parameter_.infer_flag_) {
    return NNACL_INFER_INVALID;
  }

  int *normalized_shape = param->normalized_shape_;
  size_t normalized_shape_size = param->normalized_dims_;

  if (normalized_shape_size == 0 && param->begin_norm_axis_ != 0) {
    size_t begin_norm_axis =
      param->begin_norm_axis_ < 0 ? param->begin_norm_axis_ + input->shape_size_ : param->begin_norm_axis_;
    for (size_t i = begin_norm_axis; i < input->shape_size_; ++i) {
      ShapePush(normalized_shape, &normalized_shape_size, input->shape_[i]);
    }
  }
  param->normalized_dims_ = normalized_shape_size;
  SetShapeTensor(output, input);
  return NNACL_OK;
}
