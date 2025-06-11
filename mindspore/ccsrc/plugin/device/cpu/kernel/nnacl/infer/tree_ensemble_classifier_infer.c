/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "nnacl/infer/tree_ensemble_classifier_infer.h"
#include <limits.h>
#include "nnacl/infer/infer_register.h"
#include "nnacl/tree_ensemble_classifier_parameter.h"
#include "nnacl/tensor_c_utils.h"

int TreeEnsembleClassifierInferShape(const TensorC *const *inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size,
                                     OpParameter *parameter) {
  int check_ret = CheckAugmentNullSize(inputs, inputs_size, outputs, outputs_size, parameter, 1, 2);
  if (check_ret != NNACL_OK) {
    return check_ret;
  }

  const TensorC *input = inputs[0];
  TensorC *output = outputs[0];

  SetDataTypeFormat(output, input);
  output->data_type_ = 34;
  SetDataTypeFormat(outputs[1], input);
  if (!InferFlag(inputs, inputs_size)) {
    return NNACL_INFER_INVALID;
  }

  int out_probabilities_shape[2] = {1, 2};
  int out_label_shape[1] = {1};
  out_probabilities_shape[0] = input->shape_[0];
  out_label_shape[0] = input->shape_[0];
  SetShapeArray(output, out_label_shape, 1);
  SetShapeArray(outputs[1], out_probabilities_shape, 2);

  return NNACL_OK;
}

REG_INFER(TreeEnsembleClassifier, PrimType_TreeEnsembleClassifier, TreeEnsembleClassifierInferShape)
