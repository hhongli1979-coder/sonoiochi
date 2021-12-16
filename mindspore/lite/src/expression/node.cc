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

#include "src/expression/node.h"
#include "src/expression/ops.h"
#include "src/expression/export.h"

namespace mindspore {
namespace lite {

int Node::name_id;

std::vector<EXPR *> Node::construct(const std::vector<EXPR *> &inputs) {
  if (inputs.size() >= expr()->params().size()) {
    expr()->set_params(inputs);
  } else {
    for (std::size_t i = 0; i < inputs.size(); i++) {
      expr()->set_params(i, inputs[i]);
    }
  }
  std::vector<EXPR *> res = {expr()};
  return res;
}

std::vector<EXPR *> Node::construct(const std::initializer_list<EXPR *> &inputs) {
  std::vector<EXPR *> v = inputs;
  return construct(v);
}

Node *Node::CreateWeights(int index, std::vector<int> dims, std::string name) {
  auto weights = NN::Input(dims);
  weights->set_name(this->name() + "/" + "weights");
  int size = std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>());
  weights->data()->SetSize(size);
  expr()->set_params(index, weights->expr());
  return weights;
}

void Node::RenameOps(std::string name) {
  for (auto &in : inputs()) {
    if (in != nullptr) {
      Node *node = in->node();
      if (node != nullptr) {
        if (node->name()[0] == '/') {
          node->set_name(name + node->name());
        }
      }
    }
  }
}

Node::~Node() {}

}  // namespace lite
}  // namespace mindspore
