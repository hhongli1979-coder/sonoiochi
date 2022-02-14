/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/cxx_api/expression/node_impl.h"
#include <vector>
#include "include/api/net.h"
#include "src/expression/ops.h"

namespace mindspore {
Node *Node_Impl::Input(const std::vector<int> dims, TypeId data_type, int fmt) {
  auto pnode = new (std::nothrow) Node();
  if (pnode == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate node";
    return nullptr;
  }
  pnode->impl_.reset(this);
  pnode_ = pnode;
  auto node = lite::NN::Input(dims, data_type, fmt);
  if (node == nullptr) {
    MS_LOG(ERROR) << "Cannot allocate operation";
    return nullptr;
  }
  node_ = node;
  return pnode;
}
namespace NN {
Node *Input(std::vector<int> dims, DataType data_type, int fmt) {
  Node_Impl impl;
  auto type = static_cast<TypeId>(data_type);
  return impl.Input(dims, type, fmt);
}
}  // namespace NN
}  // namespace mindspore