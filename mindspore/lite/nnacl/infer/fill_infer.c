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

#include "nnacl/infer/fill_infer.h"

int FillInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //MS_ASSERT(this->primitive_ != nullptr);
  if (parameter == NULL) return NNACL_NULL_PTR;
  const TensorC *input = inputs[0];
  TensorC *output = outputs[0];
  if (input == NULL || output == NULL) {
    //MS_LOG(ERROR) << "Fill input or output is null!";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  if (inputs_size != 1 || outputs_size != 1) {
    //MS_LOG(ERROR) << "input size: " << inputs_.size() << ", output size: " << outputs_.size();
    //return RET_INPUT_TENSOR_ERROR;
    return NNACL_INPUT_TENSOR_ERROR;
  }
  //output->set_data_type(input->data_type());
  //output->set_format(input->format());
  SetDataTypeFormat(input, output);
  FillParameter *param= (FillParameter *) parameter;
  if (!param->op_parameter_.infer_flag_) {
    return NNACL_OK;
  }

  //std::vector<int> output_shape;
  int output_shape[MAX_SHAPE_SIZE];
  size_t output_shape_size = 0;
  //for (size_t i = 0; i < GetDims().size(); i++) {
  for (size_t i = 0; i < param->num_dims_; i++) {
    //output_shape.push_back(GetDims()[i]);
    ShapePush(output_shape, &output_shape_size, param->dims_[i]);
  }
  //output->set_shape(output_shape);
  SetShapeArray(output, output_shape, output_shape_size);
  return NNACL_OK;
}