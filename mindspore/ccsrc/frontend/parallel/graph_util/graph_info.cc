/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <regex>
#include <map>

#include "frontend/parallel/graph_util/graph_info.h"
#include "debug/anf_ir_dump.h"
#include "debug/anf_ir_utils.h"
#include "debug/draw.h"
#include "utils/ms_context.h"
#include "ir/graph_utils.h"
#include "pipeline/jit/pipeline.h"

namespace mindspore {
namespace parallel {
std::vector<PrimitivePtr> FindPrimtive(const FuncGraphPtr &graph, const std::string &name) {
  AnfNodePtr ret = graph->get_return();
  MS_EXCEPTION_IF_NULL(ret);
  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(ret);
  std::vector<PrimitivePtr> prim_list;
  for (auto &node : all_nodes) {
    if (!IsValueNode<Primitive>(node)) {
      continue;
    }
    ValueNodePtr prim_node_anf = node->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(prim_node_anf);
    PrimitivePtr node_prim = prim_node_anf->value()->cast<PrimitivePtr>();
    MS_EXCEPTION_IF_NULL(node_prim);
    if (node_prim->name() == name) {
      prim_list.emplace_back(node_prim);
    }
  }
  return prim_list;
}

void DumpGraph(const FuncGraphPtr &root, const std::string &name) {
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_SAVE_GRAPHS_FLAG)) {
    draw::Draw(name + ".dot", root);
    DumpIR(name + ".ir", root);
    ExportIR(name + ".dat", "0", root);
  }
}

// Return true if the cnode is in a for-loop and loop_index indicates the i-th loop;
// otherwise return false
bool GetLoopIndexFromCNode(const CNodePtr &cnode, size_t *loop_index) {
  std::regex pattern(CELLLIST_KEYWORD_PATTERN);
  std::smatch result;
  const auto &cnode_fullname = cnode->fullname_with_scope();
  if (std::regex_search(cnode_fullname, result, pattern)) {
    if (result.length() < 2) {
      MS_LOG(EXCEPTION) << "Wrong format of fullname_with_scope: " << cnode_fullname;
    }
    *loop_index = std::stoi(result[1]);
    return true;
  }
  return false;
}

void SetOpsNumToExecutor(size_t num_ops) {
  auto executor = pipeline::ExecutorPy::GetInstance();
  executor->SetNumOpsInfo(num_ops);
}

void SettleOptimizerMultiplier(const std::vector<AnfNodePtr> &all_nodes) {
  static const std::map<std::string, double> optimizer_multiplier = {{"ApplyMomentum", 1}, {"Adam", 2}};
  for (const auto &a_node : all_nodes) {
    auto cnode = a_node->cast<CNodePtr>();
    bool bool_result = (cnode == nullptr) || (!IsValueNode<Primitive>(cnode->input(0)));
    if (bool_result) {
      continue;
    }
    ValueNodePtr prim_anf_node = cnode->input(0)->cast<ValueNodePtr>();
    PrimitivePtr prim = GetValueNode<PrimitivePtr>(prim_anf_node);
    if (prim == nullptr) {
      continue;
    }

    auto search = optimizer_multiplier.find(prim->name());
    if (search != optimizer_multiplier.end()) {
      CostModelContext::GetInstance()->set_optimizer_clone_param_copies(search->second);
      MS_LOG(INFO) << search->first << "'s multiplier: " << search->second;
    }
  }
}
}  // namespace parallel
}  // namespace mindspore
