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

#include "nnacl/infer/argmax_infer.h"

int ArgmaxInferShape(TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //MS_ASSERT(this->primitive_ != nullptr);
  if (parameter == NULL) return NNACL_ERR;
  TensorC *input = inputs[0];
  if (input == NULL) return NNACL_ERR;
  TensorC *output = outputs[0];
  if (output == NULL) return NNACL_ERR;
  //if (inputs_size != kSingleNum || outputs_size != kSingleNum) {
  if (inputs_size != 1 || outputs_size != 1) {
    //MS_LOG(ERROR) << "tensor number is error.";
    //return RET_ERROR;
    return NNACL_ERR;
  }

  output->format_ = input->format_;
  output->data_type_ = input->data_type_;
  ArgMinMaxParameter *param = (ArgMinMaxParameter *) parameter;
  if (! param->op_parameter_.infer_flag_) {
    //return RET_OK;
    return NNACL_OK;
  }
  //std::vector<int> output_shape(input->shape());
  int output_shape[MAX_SHAPE_SIZE];
  size_t output_shape_size = 0;
  ShapeSet(input->shape_, input->shape_size_, output_shape, &outputs_size);
  //auto input_shape_size = input->shape().size();
  size_t input_shape_size = input->shape_size_;
  //auto axis = GetAxis() < 0 ? GetAxis() + input_shape_size : GetAxis();
  int axis = param->axis_ < 0 ? param->axis_ + input_shape_size : param->axis_;
  if (axis >= input_shape_size || axis < 0) {
    //MS_LOG(ERROR) << "Invalid axis " << GetAxis() << ", input shape size: " << input_shape_size;
    //return RET_PARAM_INVALID;
    return NNACL_ERR;
  }
  //if (GetTopK() == 1 && !GetKeepDims()) {
  if (param->topk_ == 1 && !param->keep_dims_) {
    //output_shape.erase(output_shape.begin() + axis);
    ShapeErase(output_shape, &outputs_size, axis);
  } else {
    //output_shape[axis] = GetTopK();
    output_shape[axis] = param->topk_;
  }

  //output->set_shape(output_shape);
  SetShapeArray(output, output_shape, output_shape_size);

  return NNACL_OK;
}