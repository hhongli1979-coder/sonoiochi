/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "mindspore/lite/tools/converter/parser/caffe/caffe_relu_parser.h"

namespace mindspore {
namespace lite {
STATUS CaffeReluParser::Parse(const caffe::LayerParameter &proto, const caffe::LayerParameter &weight, OpDefT *op,
                              std::vector<TensorDefT *> *weightVec) {
  std::unique_ptr<ActivationT> attr(new ActivationT());
  attr->type = ActivationType_RELU;
  op->attr.value = attr.release();

  op->attr.type = OpT_Activation;
  // relu: negative_slope = 0, no parameter;
  // leakyrelu: negative_slope != 0;
  if (proto.has_relu_param() && proto.relu_param().has_negative_slope()) {
    float negative_slope = proto.relu_param().negative_slope();

    if (0 != negative_slope) {
      std::unique_ptr<LeakyReLUT> attrLeakyReLu(new LeakyReLUT());
      attrLeakyReLu->negativeSlope = negative_slope;
      op->attr.type = OpT_LeakyReLU;
      op->attr.value = attrLeakyReLu.release();
    }
  }
  return RET_OK;
}

CaffeNodeRegistrar g_caffeReluParser("ReLU", new CaffeReluParser());
}  // namespace lite
}  // namespace mindspore
