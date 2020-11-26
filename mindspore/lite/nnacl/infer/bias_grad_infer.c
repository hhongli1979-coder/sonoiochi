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

#include "nnacl/infer/bias_grad_infer.h"

int BiasGradInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  if (inputs_size != 1) {
    //MS_LOG(ERROR) << "BiasGrad should have one input";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  if (outputs_size != 1) {
    //MS_LOG(ERROR) << "BiasGrad should have one output";
    //return RET_ERROR;
    return NNACL_ERR;
  }
  //auto *in0 = inputs.front();
  const TensorC *in0 = inputs[0];
  TensorC *out = outputs[0];
  if(in0 == NULL) return NNACL_NULL_PTR;
  if(out == NULL) return NNACL_NULL_PTR;

  //auto inshape = in0->shape();
  int inshape[MAX_SHAPE_SIZE];
  size_t inshape_size = 0;
  ShapeSet(in0->shape_, in0->shape_size_, inshape, &inshape_size);
  //int ndim = inshape.size();
  int ndim = inshape_size;
  for (int i = 0; i < ndim - 1; i++) {
    inshape[i] = 1;
  }
  //out->set_shape(inshape);
  //out->set_data_type(in0->data_type());
  //out->set_format(in0->format());
  SetDataTypeFormat(in0, out);
  SetShapeArray(out, inshape, inshape_size);

  return NNACL_OK;
}