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

#include "nnacl/infer/binary_cross_entropy_infer.h"

int BinaryCrossEntropyInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  TensorC *x = inputs[0];
  TensorC *out = outputs[0];
  //out->set_format(x->format());
  //out->set_data_type(x->data_type());
  SetDataTypeFormat(x, out);
  //int reduction = GetReduction();
  BinaryCrossEntropyParameter *param = (BinaryCrossEntropyParameter *) parameter;
  //int reduction = GetReduction();
  int reduction = param->reduction;
  if (reduction == 1 || reduction == 2) {
    //out->set_shape({1});
    out->shape_size_ = 1;
    out->shape_[0] = 1;
  } else {
    //std::vector<int> x_shape = x->shape();
    //std::vector<int> output_shape(x_shape.size());
    //output_shape.assign(x_shape.begin(), x_shape.end());
    //out->set_shape(output_shape);
    SetShapeTensor(x, out);
  }
  //return RET_OK;
  return NNACL_OK;
}