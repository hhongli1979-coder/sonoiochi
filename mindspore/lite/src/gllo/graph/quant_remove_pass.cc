/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *conv_activation_fusion.h
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "mindspore/lite/src/gllo/graph/quant_remove_pass.h"

#include <memory>

#include "mindspore/ccsrc/utils/utils.h"
#include "mindspore/lite/schema/inner/model_generated.h"
#include "mindspore/lite/src/gllo/common/utils.h"
#include "mindspore/lite/src/ir/primitive_t_value.h"

namespace mindspore::opt {
namespace {
constexpr size_t kQuantorDequantInputIndex = 1;
constexpr size_t kQuantorDequantInputSize = 2;
constexpr size_t kDequantValueInput = 2;

const char kQuantName[] = "Quant";
const char kDequantName[] = "Dequant";

bool IsDequantNode(const BaseRef &n) {
  if (utils::isa<CNode>(n)) {
    auto cnode = utils::cast<CNodePtr>(n);
    MS_ASSERT(nullptr != cnode);
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    MS_ASSERT(nullptr != prim);
    return prim->name() == kDequantName;
  } else if (utils::isa<ValueNode>(n)) {
    auto value_node = utils::cast<ValueNodePtr>(n);
    MS_ASSERT(nullptr != value_node);
    auto prim = GetValueNode<PrimitivePtr >(value_node);
    MS_ASSERT(nullptr != prim);
    return prim->name() == kDequantName;
  }
  return false;
}

bool IsQuantNode(const BaseRef &n) {
  if (utils::isa<CNode>(n)) {
    auto cnode = utils::cast<CNodePtr>(n);
    MS_ASSERT(nullptr != cnode);
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    MS_ASSERT(nullptr != prim);
    return prim->name() == kQuantName;
  }
  return false;
}
}  // namespace
const BaseRef QuantRemovePass::DefinePattern() const {
  auto depquant_var = std::make_shared<CondVar>(IsDequantNode);
  auto value_var = std::make_shared<CondVar>(IsVNode);
  auto other_var = std::make_shared<SeqVar>();
  return VectorRef({value_var, depquant_var, other_var});
}

const AnfNodePtr QuantRemovePass::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                          const EquivPtr &) const {
  CheckIfFuncGraphIsNull(func_graph);
  CheckIfAnfNodeIsNull(node);
  if (!utils::isa<CNode>(node)) {
    MS_LOG(ERROR) << "node of in beginning of QuantRemovePass is not CNode";
  }
  CNodePtr  dequant_node = nullptr;
  auto begin_node = node->cast<CNodePtr>();
  CheckIfAnfNodeIsNull(begin_node);
  for (size_t i = 1; i < begin_node->inputs().size(); ++i) {
    auto dequant_prim = GetCNodePrimitive(begin_node->input(i));
    if (dequant_prim == nullptr || dequant_prim->name() != kDequantName) {
      continue;
    }
    dequant_node = utils::cast<CNodePtr>(begin_node->input(i));
    begin_node->set_input(i, dequant_node->input(kQuantorDequantInputIndex));

    AnfNodePtr mid_anfnode = dequant_node->input(kQuantorDequantInputIndex);
    auto mid_node = mid_anfnode->cast<CNodePtr>();
    CheckIfAnfNodeIsNull(mid_node);
    PrimitivePtr mid_prim = GetCNodePrimitive(mid_node);
    ValueNodePtr dequant_value = utils::cast<ValueNodePtr>(dequant_node->input(kDequantValueInput));
    mid_prim->set_attr("quant_weigt", dequant_value->value());

    for (size_t j = 1; j < mid_node->inputs().size(); ++j) {
      auto quant_prim = GetCNodePrimitive(mid_node->input(j));
      if (quant_prim == nullptr || quant_prim->name() != kQuantName) {
        continue;
      }
      auto quant_node = utils::cast<CNodePtr >(mid_node->input(j));
      mid_node->set_input(j, quant_node->input(kQuantorDequantInputIndex));
      mid_prim->set_attr("quant_scale", quant_prim->GetAttr("scale"));
      mid_prim->set_attr("quant_offset", quant_prim->GetAttr("offset"));
    }
  }
  return node;
}
}  // namespace mindspore::opt
