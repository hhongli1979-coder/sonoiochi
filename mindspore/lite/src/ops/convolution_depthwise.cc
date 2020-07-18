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
int DepthwiseConv2D::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) {
  if (inputs_.size() != kDoubleNum && inputs_.size() != kMultiNum) {
    MS_LOG(ERROR) << "inputs number is invalid";
    return RET_INPUT_TENSOR_ERROR;
  }
  if (outputs_.size() != kSingleNum) {
    MS_LOG(ERROR) << "output number is invalid";
    return RET_INPUT_TENSOR_ERROR;
  }
  MS_ASSERT(this->primitive == nullptr);
  auto input = inputs_.front();
  MS_ASSERT(input == nullptr);
  auto weight = inputs_.at(1);
  MS_ASSERT(weight == nullptr);
  auto output = outputs_.front();
  MS_ASSERT(output == nullptr);

  auto in_shape = input->shape();
  int input_h = in_shape.at(1);
  int input_w = in_shape.at(2);
  int output_w = 0, output_h = 0;

  auto conv_prim = this->primitive->value_as_DepthwiseConv2D();
  if (conv_prim->padMode() == schema::PadMode_SAME) {
    output_h = std::ceil((float)input_h / (float)conv_prim->strideH());
    output_w = std::ceil((float)input_w / (float)conv_prim->strideW());
  } else {  // if (conv_prim->padMode() == schema::PadMode_VALID) {
    output_h = std::ceil(((float)input_h + conv_prim->padUp() + conv_prim->padUp() -
                          ((float)conv_prim->kernelH() - 1) * (float)conv_prim->dilateH()) /
                         (float)conv_prim->strideH());
    output_w = std::ceil(((float)input_w + conv_prim->padLeft() + conv_prim->padLeft() -
                          ((float)conv_prim->kernelW() - 1) * (float)conv_prim->dilateW()) /
                         (float)conv_prim->strideW());
  } /*else {
    MS_LOG(ERROR) << "unsupported pad mode";
  }*/
  std::vector<int> out_shape{input->shape()};
  out_shape.at(1) = output_h;
  out_shape.at(2) = output_w;
  out_shape.at(3) = weight->shape()[0] * weight->shape()[3];
  output->set_shape(out_shape);
  output->SetFormat(input->GetFormat());
  output->set_data_type(input->data_type());
  output->SetFormat(input->GetFormat());
  return RET_OK;
}
}  // namespace mindspore::lite
