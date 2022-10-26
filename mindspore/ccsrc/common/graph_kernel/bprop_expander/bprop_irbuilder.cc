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

#include "common/graph_kernel/bprop_expander/bprop_irbuilder.h"
#include <set>
#include <functional>

namespace mindspore::expander::bprop {
void BpropIRBuilder::PostProcess(const NodePtrList &inputs, const NodePtr &output) {
  std::set<AnfNodePtr> visited;
  std::for_each(inputs.cbegin(), inputs.cend(), [&visited](const NodePtr &node) { return node->get(); });
  auto dout = inputs.back()->get();
  auto output_node = output->get();
  MS_EXCEPTION_IF_NULL(dout_user_);
  auto &dout_user = *dout_user_;
  std::function<void(const CNodePtr &)> dfs;
  dfs = [&dfs, &dout_user, &visited, &dout, &output_node](const CNodePtr &node) {
    for (size_t i = 1; i < node->size(); ++i) {
      const auto &inp = node->input(i);
      if (inp == dout && node != output_node) {
        (void)dout_user.emplace_back(node, i);
      }
      if (inp->isa<CNode>() && visited.count(inp) == 0) {
        (void)visited.insert(inp);
        dfs(inp->cast<CNodePtr>());
      }
    }
  };
  if (output_node->isa<CNode>()) {
    dfs(output_node->cast<CNodePtr>());
  }
}

bool BpropIRBuilder::Prepare(const NodePtrList &inputs) {
  constexpr const size_t kOutIdx = 2;
  if (inputs.size() < kOutIdx) {
    MS_LOG(WARNING) << "The inputs of Bprop [" << name_ << "] is at least 2, but got" << inputs.size();
    return false;
  }
  out_ = inputs[inputs.size() - kOutIdx];
  dout_ = inputs.back();
  return true;
}
}  // namespace mindspore::expander::bprop
