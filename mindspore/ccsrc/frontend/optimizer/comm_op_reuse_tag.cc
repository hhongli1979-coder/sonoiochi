/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/comm_op_reuse_tag.h"
#include <memory>
#include <list>
#include <vector>
#include <unordered_map>
#include "ir/func_graph.h"
#include "mindspore/core/base/core_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t COMM_REUSE_THRESHOLD = 4;
static const std::vector<PrimitivePtr> COMMUNICATION_OPS_PRIM = {
  prim::kPrimSend,     prim::kPrimReceive, prim::kPrimAllReduce, prim::kPrimAllGather,       prim::kPrimReduceScatter,
  prim::kPrimAllToAll, prim::kPrimAllSwap, prim::kPrimAllToAllv, prim::kPrimNeighborExchange};

bool is_comm_ops(const AnfNodePtr &node) {
  for (auto prim : COMMUNICATION_OPS_PRIM) {
    if (IsPrimitiveCNode(node, prim)) {
      return true;
    }
  }
  return false;
}
}  // namespace
void AddCommOpReuseTag(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  AnfNodePtr ret = graph->get_return();
  MS_EXCEPTION_IF_NULL(ret);
  std::vector<AnfNodePtr> all_nodes = DeepScopedGraphSearch(ret);
  std::unordered_map<std::string, std::vector<AnfNodePtr>> comm_op_map;
  for (auto &node : all_nodes) {
    if (!is_comm_ops(node)) {
      continue;
    }
    auto comm_prim = GetCNodePrimitive(node);
    if (comm_prim->HasAttr(parallel::FUSION) && GetValue<int64_t>(comm_prim->GetAttr(parallel::FUSION)) != 0) {
      continue;
    }
    std::string comm_name = comm_prim->name();
    auto comm_abstract = node->abstract();
    std::string shape = comm_abstract->BuildShape()->ToString();
    std::string type = comm_abstract->BuildType()->ToString();
    std::string group_name = "";
    if (comm_prim->HasAttr(parallel::GROUP)) {
      group_name = GetValue<std::string>(comm_prim->GetAttr(parallel::GROUP));
    }
    std::string map_key = comm_name + "_" + shape + "_" + type + "_" + group_name;
    MS_LOG(INFO) << "Communication op: " << node->DebugString() << " reuse info is: " << map_key;

    comm_op_map[map_key].push_back(node);
  }
  for (auto &iter : comm_op_map) {
    if (iter.second.size() > COMM_REUSE_THRESHOLD) {
      for (auto &comm_node : iter.second) {
        auto comm_cnode = comm_node->cast<CNodePtr>();
        comm_cnode->AddAttr(parallel::COMM_REUSE, MakeValue(true));
      }
    }
  }
}
}  // namespace opt
}  // namespace mindspore
