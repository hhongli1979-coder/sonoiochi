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

std::vector<EXPR *> Node::construct(const std::vector<EXPR *> &inputs) {
  expr_.set_params(inputs);
  expr_.set_node(this);
  std::vector<EXPR *> res = {&expr_};
  return res;
}

std::vector<EXPR *> Node::construct(const std::initializer_list<EXPR *> &inputs) {
  std::vector<EXPR *> v = inputs;
  return construct(v);
}

size_t Node::Load(std::string file_name, size_t offset) {
  size_t of = offset;
  std::ifstream s;
  for (auto &itr : params_) {
    of += itr->Load(s, offset);
  }
  return of;
}

Node::~Node() { free(opParam_); }

}  // namespace lite
}  // namespace mindspore
