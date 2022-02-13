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
#include "include/api/net.h"
#include "src/cxx_api/expression/node_impl.h"

namespace mindspore {
 Node *Node_Impl::SoftmaxCrossEntropy() {
  auto pnode = new (std::nothrow) Node();
  if (pnode == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate node";
    return nullptr;
  }
  pnode->impl_.reset(this);
  pnode_ = pnode;
  auto node = lite::NN::SoftmaxCrossEntropy();
  if (node == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate operation";
    return nullptr;
  }
  node_ = node;
  return pnode;
}

namespace NN {
  Node *SoftmaxCrossEntropy() {
  Node_Impl impl;
  return impl.SoftmaxCrossEntropy();
  }
}

namespace lite {

SoftmaxCrossEntropyM::SoftmaxCrossEntropyM() {
  auto param = calloc(1, sizeof(OpParameter));  // TODO what is the parameter?
  if (param == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate parameter";
    return;
  }
  expr()->SetSize(2);
  SetOpParam(param);
  set_name("SoftmaxCrossEntropy");
  set_primitive(schema::PrimitiveType_SoftmaxCrossEntropyWithLogits);
  EXPR e(this);
  e.SetSize(0);
  expr_.emplace_back(e);
}

std::vector<EXPR *> SoftmaxCrossEntropyM::Grad(EXPR *expr) { return {this->expr(1)}; }

int SoftmaxCrossEntropyM::UnPopulate(const std::unique_ptr<schema::CNodeT> &cnode) {
  auto prim = new (std::nothrow) schema::SoftmaxCrossEntropyWithLogitsT;
  if (prim == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate primitive";
    return RET_ERROR;
  }
  cnode->primitive->value.value = prim;
  return RET_OK;
}

namespace NN {
Node *SoftmaxCrossEntropy() {
  auto s = new (std::nothrow) SoftmaxCrossEntropyM();
  if (s == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate softmax node";
  }
  return s;
}
}  // namespace NN

}  // namespace lite
}  // namespace mindspore
