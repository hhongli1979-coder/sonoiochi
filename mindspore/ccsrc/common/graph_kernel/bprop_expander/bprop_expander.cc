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
#include "common/graph_kernel/bprop_expander/bprop_expander.h"

#include "utils/anf_utils.h"
#include "expander/expander_infer.h"
#include "common/graph_kernel/bprop_expander/bprop_irbuilder.h"

namespace mindspore {
namespace expander {
namespace bprop {
NodePtrList BpropExpander::ExtractInputs(const CNodePtr &cnode, const IRBuilderPtr &ir_builder) {
  NodePtrList nodes;
  nodes.reserve(cnode->size());
  (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(nodes),
                       [ir_builder](const AnfNodePtr &no) { return std::make_shared<Node>(no, ir_builder.get()); });
  return nodes;
}

AnfNodePtr BpropExpander::Run(const AnfNodePtr &node) {
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto name = AnfUtils::GetCNodeName(cnode);
  auto &factory = BpropIRBuilderFactory::Instance();
  if (!factory.HasOp(name)) {
    return nullptr;
  }
  auto infer = std::make_shared<CppInfer>();
  auto ir_builder = std::static_pointer_cast<BpropIRBuilder>(factory.GetCreator(name)(infer));
  ir_builder->SetDoutUserPtr(dout_user_);
  auto inputs = ExtractInputs(cnode, ir_builder);
  auto &attrs = GetCNodePrimitive(cnode)->attrs();
  auto output = ir_builder->Build(cnode->func_graph(), inputs, attrs);
  return output->get();
}
}  // namespace bprop
}  // namespace expander

void BuildBprop(const CNodePtr &cnode, std::vector<CNodePtr> *outputs, expander::bprop::DoutUser *dout_user) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(outputs);
  MS_EXCEPTION_IF_NULL(dout_user);
  auto expander = std::make_shared<expander::bprop::BpropExpander>(dout_user);
  auto output = expander->Run(cnode);
  if (output == nullptr) {
    MS_LOG(EXCEPTION) << "Expand failed for node " << cnode->fullname_with_scope() << " (" << cnode->ToString() << ")";
  }
  auto out_cnode = output->cast<CNodePtr>();
  if (IsPrimitiveCNode(output, prim::kPrimMakeTuple)) {
    (void)std::transform(out_cnode->inputs().cbegin() + 1, out_cnode->inputs().cend(), std::back_inserter(*outputs),
                         [](const AnfNodePtr &no) { return no->cast<CNodePtr>(); });
  } else {
    (void)outputs->emplace_back(out_cnode);
  }
}
}  // namespace mindspore
