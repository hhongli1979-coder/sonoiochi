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

#include "nnie_inplace_fusion_pass.h"
#include <string>
#include <unordered_map>
#include <set>
#include "deparser/caffe_node_deparser.h"
#include "ops/fusion/activation.h"
#include "common/utils.h"

namespace mindspore {
namespace opt {
namespace {
STATUS SetTopName(const CNodePtr &cur_cnode, const PrimitivePtr &cur_prim) {
  auto input_node = cur_cnode->input(1);
  auto input_cnode = input_node->cast<CNodePtr>();
  if (input_cnode == nullptr) {
    MS_LOG(ERROR) << "input_cnode is not a cnode";
    return RET_ERROR;
  }
  auto input_prim = GetValueNode<PrimitivePtr>(input_cnode->input(0));
  if (input_prim == nullptr) {
    MS_LOG(ERROR) << "input_prim is nullptr";
    return RET_ERROR;
  }
  auto top_name_ptr = input_prim->GetAttr(lite::kTopName);
  if (top_name_ptr != nullptr) {
    cur_prim->AddAttr(lite::kTopName, top_name_ptr);
  } else {
    MS_LOG(ERROR) << "there isn't \"top_name\" attr, which is needed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

bool NnieInplaceFusionPass::Execute(const api::FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto node_list = api::FuncGraph::TopoSort(graph->get_return());
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }
    auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (primitive == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr:" << cnode->fullname_with_scope();
      return false;
    }

    // current cnode has multi-input cnode, don't do inplace fusion
    size_t input_cnode_num = 0;
    if (nnie::GetInputCNodeNum(cnode, &input_cnode_num) != RET_OK) {
      MS_LOG(ERROR) << "get input cnode number failed.";
      return RET_ERROR;
    }
    if (input_cnode_num > 1) {
      continue;
    }

    // current cnode corresponding input cnode which has multi-output, don't do inplace fusion
    auto input_anode = cnode->input(1);
    if (input_anode->cast<CNodePtr>() == nullptr) {
      continue;
    }
    auto node_map = graph->get_manager()->node_users();
    auto &node_users = node_map[input_anode];
    if (node_users.size() > 1) {
      continue;
    }

    // define inplace pattern
    std::unordered_map<std::string, std::set<std::string>> inplace_pattern = {
      {"BatchNorm", {"Conv2DFusion", "FullConnection", "Conv2dTransposeFusion"}},
      {"ScaleFusion", {"BatchNorm", "Conv2DFusion", "FullConnection", "Conv2dTransposeFusion", "Concat"}},
      {"Activation", {"Conv2DFusion", "FullConnection", "Conv2dTransposeFusion", "BatchNorm", "ScaleFusion"}},
      {"PReLUFusion", {"Conv2DFusion", "FullConnection", "Conv2dTransposeFusion", "BatchNorm", "ScaleFusion"}}};

    std::string cur_op_type;
    if (nnie::GetPrimitiveType(cnode, &cur_op_type) != RET_OK) {
      MS_LOG(ERROR) << "get cur op type failed:" << cnode->fullname_with_scope();
      return false;
    }
    std::string input_op_type;
    if (nnie::GetPrimitiveType(input_anode, &input_op_type) != RET_OK) {
      MS_LOG(ERROR) << "get input op type failed:" << input_anode->fullname_with_scope();
      return false;
    }

    if (inplace_pattern.find(cur_op_type) == inplace_pattern.end()) {
      continue;
    } else {
      auto matched_ops = inplace_pattern.at(cur_op_type);
      if (!matched_ops.empty() && matched_ops.find(input_op_type) == matched_ops.end()) {
        continue;
      }
    }

    // do inplace fusion for specific cnode
    if (SetTopName(cnode, primitive) != RET_OK) {
      MS_LOG(ERROR) << "set top name failed";
      return false;
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
