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
int Pooling::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  MS_EXCEPTION_IF_NULL(this->primitive);
  auto input = inputs_.front();
  MS_EXCEPTION_IF_NULL(input);
  auto output = outputs_.front();
  MS_EXCEPTION_IF_NULL(output);
  int input_h = input->shape().at(1);
  int input_w = input->shape().at(2);

  auto pooling_prim = this->primitive->value_as_Pooling();
  MS_EXCEPTION_IF_NULL(pooling_prim);
  auto window_h = pooling_prim->windowH();
  auto window_w = pooling_prim->windowW();
  if (pooling_prim->global()) {
    window_h = input_h;
    window_w = input_w;
  }

  // todo: fmk type
  int output_h = 0;
  int output_w = 0;
  auto round_mode = pooling_prim->roundMode();
  if (round_mode == schema::RoundMode_FLOOR) {
    output_h =
      std::floor((input_h + pooling_prim->padUp() + pooling_prim->padDown() - window_h) / pooling_prim->strideH() + 1);
    output_w = std::floor(
      (input_w + pooling_prim->padLeft() + pooling_prim->padRight() - window_w) / pooling_prim->strideW() + 1);
  } else if (round_mode == schema::RoundMode_CEIL) {
    output_h =
      std::ceil((input_h + pooling_prim->padUp() + pooling_prim->padDown() - window_h) / pooling_prim->strideH() + 1);
    output_w = std::ceil(
      (input_w + pooling_prim->padLeft() + pooling_prim->padRight() - window_w) / pooling_prim->strideW() + 1);
  } else {
    MS_LOG(ERROR) << "unsupported round mode.";
  }
  auto input_shape = input->shape();
  input_shape.at(1) = output_h;
  input_shape.at(2) = output_w;
  output->set_shape(input_shape);
  output->set_data_type(input->data_type());
  output->SetFormat(input->GetFormat());
  return RET_OK;
}
}  // namespace mindspore::lite
