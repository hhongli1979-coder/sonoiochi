/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#define USE_DEPRECATED_API
#include "tools/optimizer/graph/cond_tensor_to_scalar.h"
#include <op_def/other_ops.h>
#include <vector>
#include <memory>
#include <algorithm>
#include <numeric>
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "include/errorcode.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/common/node_util.h"
#include "nnacl/op_base.h"
#include "mindspore/core/include/abstract/abstract_function.h"
#include "tools/common/tensor_util.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"

namespace mindspore::opt {

size_t GetNodeIndex(const AnfNodePtr &input, const CNodePtr &user_node) {
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(user_node);

  AnfNodePtrList input_list = user_node->inputs();
  auto pos = std::find(input_list.begin(), input_list.end(), input);
  if (pos == input_list.end()) {
    MS_LOG_WITH_NODE(EXCEPTION, user_node)
      << input->fullname_with_scope() << " is not the input of " << user_node->fullname_with_scope();
  }

  // The first input is Primitive and needs to be skipped.
  return std::distance(input_list.begin() + 1, pos);
}

bool CondTensorToScalarPass::Run(const FuncGraphPtr &fg) {
  MS_ASSERT(fg != nullptr);
  to_process_q.push_back(fg);
  while (!to_process_q.empty()) {
    auto cur_fg = to_process_q.front();
    to_process_q.pop_front();
    auto manager = cur_fg->manager();
    auto cur_fg_name = cur_fg->get_attr("graph_name")->ToString();
    std::set<AnfNodePtr> control_flow_nodes;
    auto node_list = TopoSort(cur_fg->get_return());
    for (auto &node : node_list) {
      MS_ASSERT(node != nullptr);
      if (utils::isa<CNodePtr>(node) && CheckPrimitiveType(node, prim::kPrimIf)) {
        control_flow_nodes.insert(node);
      }
    }
    if (control_flow_nodes.empty()) {
      MS_LOG(INFO) << cur_fg_name << " not found control flow op, no need to process.";
      continue;
    }
    for (const auto &if_node : control_flow_nodes) {
      auto prim = NewValueNode(std::make_shared<Primitive>(prim::kPrimReshape->name()));
      auto if_cnode = if_node->cast<CNodePtr>();
      auto cond_cnode = if_cnode->input(kIfCondIndex);
      std::string cond_cnode_name = cond_cnode->fullname_with_scope();
      if (std::accumulate(cond_cnode->Shape()->GetShapeVector().begin(), cond_cnode->Shape()->GetShapeVector().end(), 1,
                          [](int a, int b) { return a * b; }) != 1) {
        MS_LOG(ERROR) << cond_cnode_name << "'s shape is " << cond_cnode->Shape()->GetShapeVector() << " is not 1";
        return false;
      }
      if (cond_cnode == nullptr) {
        MS_LOG(WARNING) << cond_cnode_name << " is nullptr";
        continue;
      }
      auto reshape_node_name = cond_cnode->fullname_with_scope() + "_reshape";
      auto param_node = opt::BuildIntVecParameterNode(cur_fg, std::vector<int32_t>(), reshape_node_name);
      AnfNodePtrList inputs = {prim, cond_cnode, param_node};
      CNodePtr reshape_to_tensor = cur_fg->NewCNode(inputs);
      to_process_q.push_back(GetValueNode<std::shared_ptr<FuncGraph>>(if_cnode->input(kIfThenIndex)));
      to_process_q.push_back(GetValueNode<std::shared_ptr<FuncGraph>>(if_cnode->input(kIfElseIndex)));
      // set abstract
      TypeId type_id;
      (void)GetDataTypeFromAnfNode(cond_cnode, &type_id);

      auto tmp_abstract = std::make_shared<abstract::AbstractScalar>(kValueAny, TypeIdToType(type_id));
      reshape_to_tensor->set_abstract(tmp_abstract);
      manager->SetEdge(if_cnode, GetNodeIndex(cond_cnode, if_cnode) + 1, reshape_to_tensor);
    }
  }
  return true;
}
}  // namespace mindspore::opt
