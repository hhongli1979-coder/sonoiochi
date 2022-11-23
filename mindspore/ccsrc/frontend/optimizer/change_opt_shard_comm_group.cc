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

#include "frontend/optimizer/change_opt_shard_comm_group.h"
#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include "ir/func_graph.h"
#include "mindspore/core/ops/core_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "include/common/utils/parallel_context.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/comm_manager.h"

namespace mindspore {
namespace opt {
namespace {
inline bool is_allgather_comm_ops(const AnfNodePtr &node) {
  static const std::vector<PrimitivePtr> kAllGatherOpsPrim = {prim::kPrimMicroStepAllGather,
                                                              prim::kPrimMiniStepAllGather, prim::kPrimAllGather};
  for (const auto &prim : kAllGatherOpsPrim) {
    if (IsPrimitiveCNode(node, prim)) {
      auto allgather_instance_name = GetCNodePrimitive(node->cast<CNodePtr>())->instance_name();
      if (allgather_instance_name.find(parallel::PARALLEL_OPTIMIZER) == std::string::npos) {
        return false;
      }
      return true;
    }
  }
  return false;
}
}  // namespace

void ChangeOptShardCommGroup(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    MS_LOG(INFO) << "parallel::g_device_manager is not initialized.";
    return;
  }
  MS_EXCEPTION_IF_NULL(graph);

  if (!parallel::IsAutoParallelCareGraph(graph)) {
    return;
  }
  if (parallel::ParallelContext::GetInstance()->pipeline_stage_split_num() <= 1) {
    return;
  }
  if (parallel::ParallelContext::GetInstance()->grad_accumulation_shard()) {
    return;
  }
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(orders.cbegin(), orders.cend());
  std::unordered_map<int32_t, std::vector<CNodePtr>> fusion_opt_shard_allgather;
  for (auto &node : origin_nodes_topological) {
    MS_EXCEPTION_IF_NULL(node);
    if (!is_allgather_comm_ops(node)) {
      continue;
    }
    auto cnode_allgather = node->cast<CNodePtr>();
    auto allgather_prim = GetCNodePrimitive(cnode_allgather);
    if (!allgather_prim->HasAttr(parallel::FUSION) ||
        GetValue<int64_t>(allgather_prim->GetAttr(parallel::FUSION)) == 0) {
      continue;
    }
    int32_t fusion_id = GetValue<int64_t>(allgather_prim->GetAttr(parallel::FUSION));
    auto group_name = GetValue<std::string>(allgather_prim->GetAttr(parallel::GROUP));
    if (group_name.find(parallel::FUSION) != std::string::npos) {
      continue;
    }
    auto rank_ids = parallel::g_device_manager->FindRankListByHashName(group_name);
    if (rank_ids.empty()) {
      continue;
    }

    auto dev_list = parallel::g_device_manager->CreateDeviceListByRankList(rank_ids);
    auto new_group_name = group_name + "_fusion_" + std::to_string(fusion_id);
    parallel::Group cur_device_list;
    parallel::g_device_manager->CreateGroup(new_group_name, dev_list, &cur_device_list);
    allgather_prim->AddAttr(parallel::GROUP, MakeValue<std::string>(new_group_name));
  }
}
}  // namespace opt
}  // namespace mindspore
