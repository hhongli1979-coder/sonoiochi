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

#include "plugin/ascend/kernel_executor/remote_memory.h"
#include <vector>
#include <memory>

#include "include/common/utils/anfalgo.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "plugin/ascend/kernel_executor/kernel_select_ascend.h"
#include "plugin/ascend/kernel_executor/rts/rt_kernel_build.h"
#include "plugin/ascend/graph_optimizer/stream_assign/acl_stream_assign.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace remote_memory {
namespace {
using UserInfo = std::pair<KernelWithIndex, std::vector<KernelWithIndex>>;
using UserInfoList = std::vector<UserInfo>;

UserInfoList CollectAllNodeUsers(const CNodePtrList &nodes) {
  UserInfoList user_info_list;
  for (const CNodePtr &node : nodes) {
    for (size_t i = 0; i < node->inputs().size(); ++i) {
      const auto &input = node->input(i);
      if (input->abstract() == nullptr || !input->abstract()->isa<abstract::AbstractTensor>()) {
        continue;
      }
      const auto &cur_kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(input, 0, false);
      if (!cur_kernel_with_index.first->isa<CNode>()) {
        continue;
      }
      auto iter = std::find_if(user_info_list.begin(), user_info_list.end(),
                               [&cur_kernel_with_index](const auto &e) { return cur_kernel_with_index == e.first; });
      auto cur_user = KernelWithIndex{node, i};
      if (iter == user_info_list.end()) {
        auto new_user_info = UserInfo(cur_kernel_with_index, {cur_user});
        (void)user_info_list.emplace_back(new_user_info);
      } else {
        (iter->second).emplace_back(cur_user);
      }
    }
  }
  return user_info_list;
}

std::optional<AnfNodePtr> FindLastRealUser(const AnfNodePtr &node, const UserInfoList &user_info_list) {
  int64_t output_index = 0;
  if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
    auto cnode = node->cast<CNodePtr>();
    constexpr size_t index_pos = 2;
    auto index_value_node = cnode->input(index_pos)->cast<ValueNodePtr>();
    output_index = GetValue<int64_t>(index_value_node->value());
  }
  auto node_iter = std::find_if(user_info_list.begin(), user_info_list.end(), [&node, output_index](const auto &e) {
    if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
      auto real_data = node->cast<CNodePtr>()->input(1);
      return e.first.first == real_data && (int64_t)e.first.second == output_index;
    }
    return e.first.first == node && (int64_t)e.first.second == output_index;
  });
  if (node_iter == user_info_list.end()) {
    return std::nullopt;
  }
  const auto &node_users = node_iter->second;
  for (int i = static_cast<int>(node_users.size()) - 1; i >= 0; --i) {
    auto cur_node_user = node_users[i].first;
    if (!IsPrimitiveCNode(cur_node_user, prim::kPrimCopyToHost)) {
      return cur_node_user;
    }
  }
  return std::nullopt;
}
}  // namespace
void AdjustExecutionOrderForRemoteMemoryOps(const KernelGraphPtr &kernel_graph) {
  CNodePtrList new_execution_order{};
  const auto &all_node_users = CollectAllNodeUsers(kernel_graph->execution_order());
  for (const auto node : kernel_graph->execution_order()) {
    if (IsPrimitiveCNode(node, prim::kPrimCopyToDevice)) {
      continue;
    }
    // ToRemote node should execute right after data is created.
    if (IsPrimitiveCNode(node, prim::kPrimCopyToHost)) {
      constexpr size_t data_index = 1;
      auto data_node = node->input(data_index);
      auto data_node_iter = std::find(new_execution_order.begin(), new_execution_order.end(), data_node);
      MS_EXCEPTION_IF_CHECK_FAIL(data_node_iter != new_execution_order.end(), "Find data_node failed.");
      new_execution_order.insert(data_node_iter + 1, node);
      continue;
    }
    const auto &inputs = node->inputs();
    for (auto input : inputs) {
      if (!IsPrimitiveCNode(node, prim::kPrimCopyToDevice)) {
        continue;
      }
      MS_EXCEPTION_IF_CHECK_FAIL(node->has_user_data("prefetch_distance"), "Fail to find prefetch distance for node");
      auto cnode = node->cast<CNodePtr>();
      constexpr size_t data_index = 1;
      auto data_node = cnode->input(data_index);
      size_t upper_bound_index = 0;
      if (data_node->isa<CNode>()) {
        auto upper_bound_iter = std::find(new_execution_order.begin(), new_execution_order.end(), data_node);
        MS_EXCEPTION_IF_CHECK_FAIL(upper_bound_iter != new_execution_order.end(), "Fail to find data node");
        upper_bound_index = std::distance(new_execution_order.begin(), upper_bound_iter) + 1;
      }
      size_t custom_prefetch_distance = *(node->user_data<size_t>("prefetch_distance"));
      if (new_execution_order.size() - 1 - custom_prefetch_distance <= upper_bound_index) {
        MS_LOG(EXCEPTION) << "Prefetch distance is too large";
      }
      (void)new_execution_order.insert(
        new_execution_order.begin() + new_execution_order.size() - 1 - custom_prefetch_distance, node);
    }
    (void)new_execution_order.emplace_back(node);
  }
  kernel_graph->set_execution_order(new_execution_order);
}

void AddEventToRemoteMemoryOps(const KernelGraphPtr &kernel_graph) {
  CNodePtrList new_execution_order{};
  const auto &nodes = kernel_graph->execution_order();
  const auto &all_node_users = CollectAllNodeUsers(nodes);
  std::unordered_map<AnfNodePtr, AnfNodePtrList> copy_to_remote_event_map;
  int distance = 0;
  // todo: tmp control.
  if (common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_RELEASE_DISTANCE") != "") {
    distance = std::stoi(common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_RELEASE_DISTANCE"));
  }
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto &node = nodes[i];
    if (IsPrimitiveCNode(node, prim::kPrimCopyToHost)) {
      auto process_stream_id = AnfAlgo::GetStreamId(node);
      auto wait_stream_id = 0;

      auto cnode = node->cast<CNodePtr>();
      auto data_node = cnode->input(1);
      const auto &send_recv_pair =
        AclStreamAssign::GetInstance().CreateSendReceive(NOT_NULL(kernel_graph), process_stream_id, wait_stream_id);
      (void)new_execution_order.emplace_back(node);
      (void)new_execution_order.emplace_back(send_recv_pair.first);
      auto data_node_last_user = FindLastRealUser(data_node, all_node_users);
      AnfNodePtr insert_node = nullptr;
      if (data_node_last_user.has_value()) {
        auto last_user_node = data_node_last_user.value();
        auto last_user_node_iter = std::find(nodes.begin(), nodes.end(), last_user_node);
        MS_EXCEPTION_IF_CHECK_FAIL(last_user_node_iter != nodes.end(), "Fail to find last user node.");
        insert_node = *(last_user_node_iter + distance);
      } else {
        auto node_iter = std::find(nodes.begin(), nodes.end(), node);
        MS_EXCEPTION_IF_CHECK_FAIL(node_iter != nodes.end(), "Fail to find node");
        insert_node = *(node_iter + distance);
      }
      MS_EXCEPTION_IF_NULL(insert_node);
      auto copy_to_remote_event_map_iter = copy_to_remote_event_map.find(insert_node);
      if (copy_to_remote_event_map_iter == copy_to_remote_event_map.end()) {
        copy_to_remote_event_map[insert_node] = {send_recv_pair.second};
      } else {
        copy_to_remote_event_map[insert_node].emplace_back(send_recv_pair.second);
      }
    } else {
      (void)new_execution_order.emplace_back(node);
    }
    auto iter = copy_to_remote_event_map.find(node);
    if (iter != copy_to_remote_event_map.end()) {
      const auto &all_recv_nodes = iter->second;
      for (const auto recv_node : all_recv_nodes) {
        (void)new_execution_order.emplace_back(recv_node->cast<CNodePtr>());
      }
      copy_to_remote_event_map.erase(iter);
    }
  }
  MS_EXCEPTION_IF_CHECK_FAIL(copy_to_remote_event_map.empty(), "Remain recv node to insert.");
  kernel_graph->set_execution_order(new_execution_order);
}
}  // namespace remote_memory
}  // namespace ascend
}  // namespace device
}  // namespace mindspore