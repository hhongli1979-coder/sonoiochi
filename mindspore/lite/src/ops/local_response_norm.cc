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

namespace mindspore::lite {
int LocalResponseNormalization::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  MS_EXCEPTION_IF_NULL(this->primitive);
  if (inputs_.size() != kSingleNum) {
    MS_LOG(ERROR) << "LocalResponseNormalization should have one inputs";
    return RET_INPUT_TENSOR_ERROR;
  }
  if (outputs_.size() != kSingleNum) {
    MS_LOG(ERROR) << "LocalResponseNormalization should have one outputs";
    return RET_INPUT_TENSOR_ERROR;
  }

  auto input_tensor = inputs_.front();
  auto out_tensor = outputs_.front();
  MS_EXCEPTION_IF_NULL(input_tensor);
  MS_EXCEPTION_IF_NULL(out_tensor);

  auto local_response_norm_prim = this->primitive->value_as_LocalResponseNormalization();
  MS_EXCEPTION_IF_NULL(local_response_norm_prim);

  auto in_shape = input_tensor->shape();

  out_tensor->set_shape(in_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  return RET_OK;
}
}  // namespace mindspore::lite