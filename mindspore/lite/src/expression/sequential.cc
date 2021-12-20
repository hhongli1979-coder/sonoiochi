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
#include "src/expression/sequential.h"

namespace mindspore {
namespace lite {

void Sequential::Add(Node *node) {
  std::string name = this->name().empty() ? node->name() : this->name() + "/" + node->name();
  node->set_name(name);
  PushOp(node);
  list_.push_back(node);
}

std::vector<EXPR *> Sequential::construct(const std::vector<EXPR *> &inputs) {
  auto x = inputs;
  for (auto node : list_) {
    x = (*node)(x);
  }
  return x;
}
}  // namespace lite
}  // namespace mindspore