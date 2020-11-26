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

#include "nnacl/infer/broadcast_to.h"

const int kBroadcastToInputNum = 1;
const int kBroadcastToOnnxInputNum = 2;
const int kBroadcastToOutputNum = 1;
int BroadcastToInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  if (inputs_size != kBroadcastToInputNum && inputs_size != kBroadcastToOnnxInputNum) {
    //MS_LOG(ERROR) << "input size:" << inputs.size();
    //return RET_PARAM_INVALID;
    return NNACL_ERR;
  }
  if (outputs_size != kBroadcastToOutputNum) {
    //MS_LOG(ERROR) << "output size:" << outputs.size();
    //return RET_PARAM_INVALID;
    return NNACL_ERR;
  }

  //auto input = inputs.at(0);
  const TensorC *input = inputs[0];
  //outputs[0]->set_format(input->format());
  outputs[0]->format_ = input->format_;
  //outputs[0]->set_data_type(input->data_type());
  outputs[0]->data_type_ = input->data_type_;
  if (!parameter->infer_flag_) {
    //return RET_OK;
    return NNACL_OK;
  }
  //std::vector<int32_t> dst_shape(GetDstShape());
  BroadcastToParameter *param =  (BroadcastToParameter *) parameter;
  int32_t dst_shape[MAX_SHAPE_SIZE];
  size_t dst_shape_size = param->shape_size_;
  for (size_t i = 0; i < dst_shape_size; i++) {
    dst_shape[i] = param->shape_[i];
  }
  for (size_t i = 0; i < dst_shape_size; ++i) {
    if (dst_shape[i] == -1) {
      dst_shape[i] = inputs[0]->shape_[i];
    }
  }
  //auto input_shape = input->shape();
  const int *input_shape = input->shape_;
  size_t input_shape_size = input->shape_size_;
  //std::vector<int> shape(dst_shape.size());
  int shape[MAX_SHAPE_SIZE];
  size_t shape_size = dst_shape_size;
  int input_shape_index = input_shape_size - 1;
  if (input_shape_size > dst_shape_size) {
    //MS_LOG(ERROR) << "input shape size " << input_shape.size() << " should <= broadcast to shape size "
    //              << dst_shape.size() << "!";
    //return RET_PARAM_INVALID;
    return NNACL_ERR;
  }

  for (int i = dst_shape_size - 1; i >= 0; --i) {
    if (dst_shape[i] < 0) {
      //MS_LOG(ERROR) << "shape[" << i << "] = " << dst_shape[i] << " ] should be > 0!";
      //return RET_PARAM_INVALID;
      return NNACL_ERR;
    }
    if (input_shape_index >= 0) {
      int dim = input_shape[input_shape_index];
      if (dim != dst_shape[i] && dim != 1) {
        //MS_LOG(ERROR) << "Invalid broadcast shape!";
        //return RET_PARAM_INVALID;
        return NNACL_ERR;
      }
    }
    shape[i] = dst_shape[i];
    --input_shape_index;
  }
  //outputs[0]->set_shape(shape);
  SetShapeArray(outputs[0], shape, shape_size);
  //return RET_OK;
  return NNACL_OK;
}