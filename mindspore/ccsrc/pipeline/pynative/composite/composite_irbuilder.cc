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

#include "pipeline/pynative/composite/composite_irbuilder.h"

#include <algorithm>
#include <vector>
#include <limits>
#include "include/common/utils/utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace expander {
namespace composite {

bool CompositeIRBuilder::Run(const NodePtrList &inputs, const DAttr &attrs, CNodePtrList *outputs) {
  MS_EXCEPTION_IF_NULL(outputs);
  if (!CompositeIRBuilderFactory::Instance().HasOp(name())) {
    return false;
  }
  inputs_ptr_ = &inputs;
  attrs_ptr_ = &attrs;
  auto func = CompositeIRBuilderFactory::Instance().GetBuilder(name());
  auto output_nodes = func(this);
  outputs->reserve(output_nodes.size());
  for (auto node : output_nodes) {
    auto cnode = node->get<CNodePtr>();
    if (!cnode) {
      MS_LOG(ERROR) << "node " << node->get()->abstract();
    } else {
      outputs->push_back(cnode);
    }
  }
  // (void)std::transform(output_nodes.cbegin(), output_nodes.cend(), std::back_inserter(*outputs),
  //                      [](const NodePtr &node) {
  //                        auto cnode = node->get<CNodePtr>();
  //                        MS_LOG(ERROR) << "node " << node->get()->abstract();
  //                        MS_EXCEPTION_IF_NULL(cnode);
  //                        return cnode;
  //                      });
  return true;
}

ValuePtr CompositeIRBuilder::GetAttr(const std::string &attr) const {
  auto iter = attrs_ptr_->find(attr);
  if (iter != attrs_ptr_->end()) {
    return iter->second;
  }
  MS_LOG(WARNING) << "The attr " << attr << " does not exist in op " << name();
  return nullptr;
}

NodePtr CompositeIRBuilder::GetInput(size_t i) const {
  if (i >= inputs_ptr_->size()) {
    MS_LOG(EXCEPTION) << "For " << name_ << ", the index " << i << " is out of range of inputs size "
                      << inputs_ptr_->size();
  }
  return (*inputs_ptr_)[i];
}

ValuePtr CompositeIRBuilder::GetAttr(const NodePtr &node, const std::string &attr) const {
  auto p = GetCNodePrimitive(node->get());
  MS_EXCEPTION_IF_NULL(p);
  return p->GetAttr(attr);
}

int64_t CompositeIRBuilder::GetSize(const NodePtr &node) const {
  auto shape = GetShape(node);
  return std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<int64_t>());
}
}  // namespace composite
}  // namespace expander
}  // namespace mindspore
