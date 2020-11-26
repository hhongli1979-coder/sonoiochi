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

#include "nnacl/infer/apply_momentum.h"

int ApplyMomentumInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  if (inputs_size != 5) {
    //MS_LOG(ERROR) << "ApplyMomentum should have at least 5 input tensors";
    //return RET_ERROR;
    return NNACL_ERR;
  }

  if (inputs[0]->elements_num_ != inputs[1]->elements_num_ || inputs[0]->elements_num_ != inputs[3]->elements_num_ ||
      inputs[2]->elements_num_ != 1 || inputs[4]->elements_num_ != 1) {
    //MS_LOG(ERROR) << "error input data size!";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  if (outputs_size != 0) {
    TensorC *out = outputs[0];
    if (out == NULL) return NNACL_ERR;
    out->data_type_ = inputs[0]->data_type_;
    out->format_ = inputs[0]->format_;
    out->shape_size_ = 1;
    out->shape_[0] = 1;
  }

  return NNACL_OK;
}