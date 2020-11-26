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

#include "nnacl/infer/concat_infer.h"

const int kConcatOutputNum = 1;
int ConcatInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //if (this->primitive_ == nullptr) {
  //  MS_LOG(ERROR) << "primitive is nullptr!";
  //  return RET_PARAM_INVALID;
  //}
  if (parameter == NULL) {
    return NNACL_ERR;
  }
  //auto input0 = inputs_.front();
  const TensorC *input0 = inputs[0];
  //auto output = outputs_.front();
  TensorC *output = outputs[0];
  if (outputs_size != kConcatOutputNum) {
    //MS_LOG(ERROR) << "output size is error";
    //return RET_PARAM_INVALID;
    return NNACL_ERR;
  }
  //output->set_data_type(input0->data_type());
  output->data_type_ = input0->data_type_;
  //output->set_format(input0->format());
  output->format_ = input0->format_;
  if (!parameter->infer_flag_) {
    //return RET_OK;
    return NNACL_OK;
  }

  //auto input0_shape = inputs_.at(0)->shape();
  const int *input0_shape = inputs[0]->shape_;
  size_t input0_shape_size = inputs[0]->shape_size_;

  ConcatParameter * param = (ConcatParameter *) parameter;
  //auto axis = GetAxis() < 0 ? GetAxis() + input0_shape_size : GetAxis();
  int axis = param->axis_ < 0 ? param->axis_ + input0_shape_size : param->axis_;
  if (axis < 0 || axis >= input0_shape_size) {
    //MS_LOG(ERROR) << "Invalid axis: " << axis;
    //return RET_PARAM_INVALID;
    return NNACL_ERR;
  }
  //auto input0_shape_without_axis = input0_shape;
  int input0_shape_without_axis[MAX_SHAPE_SIZE];
  size_t input0_shape_without_axis_size = 0;
  ShapeSet(input0_shape, input0_shape_size, input0_shape_without_axis, &input0_shape_without_axis_size);
  //for (size_t i = 0; i < input0_shape_size; i++) {
  //  input0_shape_without_axis[i] = input0_shape[i];
  //}
  //size_t input0_shape_without_axis_size = input0_shape_size;

  //input0_shape_without_axis.erase(input0_shape_without_axis.begin() + axis);
  ShapeErase(input0_shape_without_axis, &input0_shape_without_axis_size, axis);
  int output_axis_dim = input0_shape[axis];
  for (size_t i = 1; i < inputs_size; ++i) {
    //auto shape_tmp = inputs_.at(i)->shape();
    int shape_tmp[MAX_SHAPE_SIZE];
    size_t shape_tmp_size = 0;
    ShapeSet(inputs[i]->shape_, inputs[i]->shape_size_, shape_tmp, &shape_tmp_size);
    if (shape_tmp_size != input0_shape_size) {
      //MS_LOG(ERROR) << "All inputs should have the same dim num!";
      //return RET_PARAM_INVALID;
      return NNACL_ERR;
    }
    int axis_tmp = shape_tmp[axis];
    //shape_tmp.erase(shape_tmp.begin() + axis);
    ShapeErase(shape_tmp, &shape_tmp_size, axis);
    //if (input0_shape_without_axis != shape_tmp) {
    if (!ShapeEqual(input0_shape_without_axis, input0_shape_without_axis_size, shape_tmp, shape_tmp_size)) {
      //MS_LOG(ERROR) << "Inputs should have the same dim except axis!";
      //return RET_PARAM_INVALID;
      return NNACL_ERR;
    }
    output_axis_dim += axis_tmp;
  }
  //auto output_shape = input0_shape;
  //output_shape[axis] = output_axis_dim;
  int output_shape[MAX_SHAPE_SIZE];
  size_t output_shape_size = input0_shape_size;
  for (size_t i = 0; i < input0_shape_size; i++) {
    output_shape[i] = input0_shape[i];
  }
  output_shape[axis] = output_axis_dim;
  SetShapeArray(outputs[0], output_shape, output_shape_size);
  //outputs_[0]->set_shape(output_shape);
  //return RET_OK;
  return NNACL_OK;
}