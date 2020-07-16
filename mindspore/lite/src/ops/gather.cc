/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "src/ops/ops.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/ir/tensor.h"

namespace mindspore::lite {
int Gather::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  MS_EXCEPTION_IF_NULL(this->primitive);
  if (inputs_.size() != kDoubleNum) {
    MS_LOG(ERROR) << "Gather should have two inputs";
    return RET_INPUT_TENSOR_ERROR;
  }
  if (outputs_.size() != kSingleNum) {
    MS_LOG(ERROR) << "Gather should have one outputs";
    return RET_INPUT_TENSOR_ERROR;
  }

  auto input_tensor = inputs_.at(0);
  auto indices_tensor = inputs_.at(1);
  auto out_tensor = outputs_.front();
  MS_EXCEPTION_IF_NULL(input_tensor);
  MS_EXCEPTION_IF_NULL(indices_tensor);
  MS_EXCEPTION_IF_NULL(out_tensor);

  auto gather_prim = this->primitive->value_as_Gather();
  MS_EXCEPTION_IF_NULL(gather_prim);

  int axis = gather_prim->axis();
  int batch_dims = gather_prim->batchDims();

  if (axis < 0) {
    axis += input_tensor->shape().size();
  }

  auto indices_shape = indices_tensor->shape();
  int indices_rank = indices_shape.size();

  if (indices_rank < batch_dims + 1) {
    MS_LOG(ERROR) << "input[1]'s rank is less than batchDim + 1";
    return RET_ERROR;
  }

  if (batch_dims != 0) {
    MS_LOG(ERROR) << "batchDims  " << batch_dims << " != 0, which is not support";
    return RET_ERROR;
  }

  auto in_shape = input_tensor->shape();
  int in_rank = in_shape.size();
  if (in_rank < axis + 1) {
    MS_LOG(ERROR) << "input[0]'s rank is less than axis + 1";
    return RET_ERROR;
  }

  std::vector<int> out_shape{in_shape};

  out_shape.erase(out_shape.begin() + axis);

  for (size_t i = 0; i < indices_rank; i++) {
    out_shape.insert(out_shape.begin() + axis, indices_shape[i]);
  }

  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return RET_OK;
}
}  // namespace mindspore::lite