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
int TopK::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  if (inputs_.size() != kSingleNum || outputs_.size() != kDoubleNum) {
    MS_LOG(ERROR) << "input size: " << inputs_.size() << ", output size: " << outputs_.size();
    return RET_INPUT_TENSOR_ERROR;
  }
  auto input = inputs_.front();
  MS_EXCEPTION_IF_NULL(input);
  auto output0 = outputs_.front();
  MS_EXCEPTION_IF_NULL(output0);
  auto output1 = outputs_.at(1);
  MS_EXCEPTION_IF_NULL(output1);
  auto topk_prim = this->primitive->value_as_TopK();
  MS_EXCEPTION_IF_NULL(topk_prim);

  output0->set_shape(input->shape());
  output0->set_data_type(input->data_type());
  output0->shape().back() = topk_prim->k();

  output1->set_shape(input->shape());
  output1->set_data_type(input->data_type());
  output1->shape().back() = topk_prim->k();
  return RET_OK;
}
}  // namespace mindspore::lite
