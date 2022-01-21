/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "src/expression/ops/softmaxCE.h"

namespace mindspore {
namespace lite {

SoftmaxCrossEntropyM::SoftmaxCrossEntropyM() {
  auto param = malloc(sizeof(OpParameter));  // TODO what is the parameter?
  expr()->SetSize(2);
  SetOpParam(param);
  set_primitive(schema::PrimitiveType_SoftmaxCrossEntropyWithLogits);
  EXPR e(this);
  e.SetSize(0);
  expr_.emplace_back(e);
}

std::vector<EXPR *> SoftmaxCrossEntropyM::Grad(EXPR *expr) {
  std::vector<EXPR *> res = {this->expr(1)};
  return res;
}

std::unique_ptr<mindspore::schema::CNodeT> SoftmaxCrossEntropyM::CreateCNode(std::vector<uint32_t> inputIndex,
                                                                             std::vector<uint32_t> outputIndex) {
  auto node = CNode(inputIndex, outputIndex);
  auto prim = new schema::SoftmaxCrossEntropyWithLogitsT;
  node->primitive->value.value = prim;
  return node;
}

namespace NN {
Node *SoftmaxCrossEntropy() {
  auto s = new SoftmaxCrossEntropyM();
  return s;
}
}  // namespace NN

}  // namespace lite
}  // namespace mindspore
