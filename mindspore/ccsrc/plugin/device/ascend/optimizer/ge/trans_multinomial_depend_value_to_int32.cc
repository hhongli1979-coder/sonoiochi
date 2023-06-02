/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ge/trans_multinomial_depend_value_to_int32.h"

#include <string>
#include <vector>
#include <memory>

#include "abstract/ops/primitive_infer_map.h"
#include "include/common/utils/utils.h"
#include "utils/ms_context.h"
#include "utils/anf_utils.h"

namespace mindspore::opt {
namespace {
constexpr auto kNumSampleInputIndex = 2;
ValuePtr TransValueToInt32(const AnfNodePtr &input) {
  auto ori_value_node = input->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(ori_value_node);
  auto ori_value = ori_value_node->value();
  MS_EXCEPTION_IF_NULL(ori_value);
  if (!ori_value->isa<Int64Imm>()) {
    MS_LOG(WARNING) << "Value is not int64 scalar";
    return nullptr;
  }

  auto value_int64 = ori_value->cast<Int64ImmPtr>();
  MS_EXCEPTION_IF_NULL(value_int64);
  return std::make_shared<Int32Imm>(value_int64->value());
}
}  // namespace

const BaseRef TransMultinomialDependValueToInt32::DefinePattern() const {
  VarPtr x1 = std::make_shared<Var>();
  VarPtr x2 = std::make_shared<Var>();
  return VectorRef({prim::kPrimMultinomial, x1, x2});
}

const AnfNodePtr TransMultinomialDependValueToInt32::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                             const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  // trans depend value from int64 to int32 in call acl mode
  auto inputs = cnode->inputs();
  std::vector<AnfNodePtr> new_inputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i == kNumSampleInputIndex) {
      auto value = TransValueToInt32(inputs[i]);
      if (value == nullptr) {
        return node;
      }
      auto new_value_node = kernel_graph->NewValueNode(value->ToAbstract(), value);
      kernel_graph->RemoveNodeFromGraph(inputs[i]);
      (void)new_inputs.emplace_back(new_value_node);
    } else {
      new_inputs.emplace_back(inputs[i]);
    }
  }

  auto new_node = kernel_graph->NewCNodeWithInfos(new_inputs, cnode);
  new_node->set_abstract(cnode->abstract());
  new_node->set_inputs(new_inputs);
  return new_node;
}
}  // namespace mindspore::opt
