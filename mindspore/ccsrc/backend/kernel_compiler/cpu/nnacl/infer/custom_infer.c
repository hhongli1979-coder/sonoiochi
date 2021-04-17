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

#include <string.h>
#include "nnacl/infer/custom_infer.h"
#include "nnacl/infer/infer_register.h"

int CustomInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                     OpParameter *parameter) {
  const TensorC *input = inputs[0];
  if (inputs_size < 1) {
    return NNACL_ERR;
  }
  if (outputs_size == 0) {
    return NNACL_ERR;
  }
  if (!parameter->infer_flag_) {
    return NNACL_INFER_INVALID;
  }

  CustomParameter *param = (CustomParameter *)parameter;
  char buf[MAX_SIZE];
  memcpy(buf, param->output_info_, param->output_info_size_ * sizeof(char));

  int id = 0;
  char delims[] = ",";
  char *res = NULL;
  char *save_ptr = NULL;
  res = strtok_r(buf, delims, &save_ptr);
  while (res != NULL && id < outputs_size) {
    outputs[id]->format_ = input->format_;
    outputs[id]->data_type_ = kNumberTypeFloat32;
    int64_t ndims = strtol(res, &res, 10);
    int j = 0;
    for (; j < ndims; j++) {
      res = strtok_r(NULL, delims, &save_ptr);
      outputs[id]->shape_[j] = (int)strtol(res, &res, 10);
    }
    outputs[id]->shape_size_ = j;
    id = id + 1;
  }
  return NNACL_OK;
}

REG_INFER(Custom, PrimType_Custom, CustomInferShape)
