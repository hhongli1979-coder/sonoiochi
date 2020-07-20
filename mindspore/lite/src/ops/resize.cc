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
#include "src/backend/arm/opclib/op_base.h"

namespace mindspore::lite {
namespace {
constexpr int kInputRank = 4;
}  // namespace
int Resize::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) {
  auto input = inputs_.front();
  if (input == nullptr) {
    return RET_NULL_PTR;
  }
  auto output = outputs_.front();
  if (output == nullptr) {
    return RET_NULL_PTR;
  }
  auto resize = GetAttrbute();
  auto new_height = resize->newHeight();
  auto new_width = resize->newWidth();
  MS_ASSERT(input->shape().size() == kInputRank);
  std::vector<int> output_shape(input->shape());
  auto channel = output_shape[3];
  output_shape.insert(output_shape.cbegin() + 1, UP_DIV(channel, C4NUM));
  output_shape.push_back(C4NUM);
  output->set_shape(output_shape);
  output->set_data_type(input->data_type());
  return RET_OK;
}
}  // namespace mindspore::lite
