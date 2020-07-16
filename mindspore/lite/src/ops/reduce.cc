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
int Reduce::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  MS_ASSERT(inputs_.size() == kSingleNum);
  MS_EXCEPTION_IF_NULL(this->primitive);
  auto input = inputs_.front();
  MS_EXCEPTION_IF_NULL(input);
  auto output = outputs_.front();
  MS_EXCEPTION_IF_NULL(output);
  auto reduce_prim = this->primitive->value_as_Reduce();
  std::vector<int> in_shape = input->shape();
  std::vector<int> out_shape;
  auto num_axes = reduce_prim->axes()->size();
  std::vector<int> axes;
  axes.insert(axes.begin(), reduce_prim->axes()->begin(), reduce_prim->axes()->end());
  auto keep_dims = reduce_prim->keepDims();
  for (size_t i = 0; i < in_shape.size(); i++) {
    bool is_axis = false;
    for (int idx = 0; idx < num_axes; ++idx) {
      int axes_i = axes[idx];
      if (axes_i == i) {
        is_axis = true;
        break;
      }
    }
    if (is_axis) {
      if (keep_dims) {
        out_shape.push_back(1);
      }
    } else {
      out_shape.push_back(in_shape[i]);
    }
  }
  output->set_shape(out_shape);
  output->set_data_type(input->data_type());
  return RET_OK;
}
}  // namespace mindspore::lite
