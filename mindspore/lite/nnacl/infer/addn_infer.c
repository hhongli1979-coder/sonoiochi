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

#include "nnacl/infer/addn_infer.h"

const int kLeastInputNum = 2;
int AddnInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //MS_ASSERT(this->primitive_ != nullptr);
  if (parameter == NULL) return NNACL_ERR;
  //auto input = inputs.front();
  const TensorC *input = inputs[0];
  //MS_ASSERT(input != nullptr);
  if (input == NULL) return NNACL_ERR;
  TensorC *output = outputs[0];
  //MS_ASSERT(output != nullptr);
  if (output ==NULL) return NNACL_ERR;
  if (inputs_size < kLeastInputNum) {
    //MS_LOG(ERROR) << "input size" << inputs.size() << " is error!";
    //return RET_INPUT_TENSOR_ERROR;
    return NNACL_ERR;
  }
  //output->set_format(input->format());
  output->format_ = input->format_;
  //output->set_data_type(input->data_type());
  output->data_type_ = input->data_type_;
  if (!parameter->infer_flag_) {
    //return RET_OK;
    return NNACL_OK;
  }
  //output->set_shape(input->shape());
  ShapeSet(input->shape_, input->shape_size_, output->shape_, &(output->shape_size_));

  // make sure all elements have the same size or 1 (broadcasting) in all dimensions
  for (size_t i = 1; i < inputs_size; ++i) {
    //if (inputs.at(i)->shape().size() != inputs.at(0)->shape().size()) {
    if (inputs[i]->shape_size_ != inputs[0]->shape_size_) {
      //MS_LOG(ERROR) << "AddN inputs shape is not equal!";
      //return RET_INPUT_TENSOR_ERROR;
      return NNACL_ERR;
    }
    //if (inputs.at(i)->data_type() != inputs.at(0)->data_type()) {
    if (inputs[i]->data_type_ != inputs[0]->data_type_) {
      //MS_LOG(ERROR) << "AddN all input data type should be the same!";
      //return RET_INPUT_TENSOR_ERROR;
      return NNACL_ERR;
    }
  }

  //for (size_t d = 0; d < input->shape().size(); ++d) {
  for (size_t d = 0; d < input->shape_size_; ++d) {
    //int max_dim = input->shape().at(d);
    int max_dim = input->shape_[d];
    for (size_t i = 1; i < inputs_size; ++i) {
      //if (inputs.at(i)->shape().at(d) > max_dim) {
      if (inputs[i]->shape_[d] > max_dim) {
        //max_dim = inputs.at(i)->shape().at(d);
        max_dim = inputs[i]->shape_[d];
      }
    }
    for (size_t i = 1; i < inputs_size; ++i) {
      if ((inputs[0]->shape_[d] != max_dim) && (inputs[0]->shape_[d] != 1)) {
        //MS_LOG(ERROR) << "AddN inputs shape is not equal!";
        //return RET_INPUT_TENSOR_ERROR;
        return NNACL_ERR;
      }
    }
    //output->shape()[d] = max_dim;  // set the biggest dimension in the output tensor
    output->shape_[d] = max_dim;  // set the biggest dimension in the output tensor
  }

  //return RET_OK;
  return NNACL_OK;
}