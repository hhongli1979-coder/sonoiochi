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

namespace mindspore {
namespace remote_memory {
namespace {
using UserInfo = std::pair<KernelWithIndex, std::vector<KernelWithIndex>>;
using UserInfoList = std::vector<UserInfo>;
using AbsoluteDistance = std::pair<KernelWithIndex, size_t>;
using AbsoluteDistanceList = std::vector<AbsoluteDistance>;
using RelativeDistance = std::pair<std::pair<KernelWithIndex, KernelWithIndex>, size_t>;
using RelativeDistanceList = std::vector<RelativeDistance>;
using ReplaceInfo = std::pair<KernelWithIndex, std::vector<KernelWithIndex>>;
using ReplaceInfoList = std::vector<ReplaceInfo>;
using OffloadInfo = std::pair<KernelWithIndex, ReplaceInfoList>;
using OffloadInfoList = std::vector<OffloadInfo>;

bool NeedOffloadParameter(const KernelGraphPtr &kernel_graph) {
  return kernel_graph->has_user_data("offload_parameter");
}

bool NeedOffloadActivation(const KernelGraphPtr &kernel_graph) {
  return kernel_graph->has_user_data("offload_activation");
}

bool NeedOffloadGrad(const KernelGraphPtr &kernel_graph) {
  return kernel_graph->has_user_data("offload_grad");
}

bool NeedOffload(const KernelGraphPtr &kernel_graph) {
  return NeedOffloadParameter(kernel_graph) || NeedOffloadActivation(kernel_graph) || NeedOffloadGrad(kernel_graph);
}

CNodePtr BuildCopyNode(const KernelGraphPtr &kernel_graph, const AnfNodePtr &data_node, bool D2H) {
  const std::string &prim_name = D2H ? prim::kPrimCopyToRemote->name() : prim::kPrimCopyToDevice->name();
  auto prim = std::make_shared<Primitive>(prim_name);
  auto depend_node = kernel_graph->NewValueNode(MakeValue(false));
  depend_node->set_abstract(std::make_shared<abstract::AbstractScalar>(false));
  auto ret_node = kernel_graph->NewCNode({NewValueNode(prim), data_node, depend_node, depend_node});
  ret_node->set_abstract(data_node->abstract());
  device::ascend::GenerateKernelBuildInfo(ret_node, RT_KERNEL);
  auto kernel_mod_ptr = kernel::RtOpBuild(ret_node);
  MS_EXCEPTION_IF_NULL(kernel_mod_ptr);
  AnfAlgo::SetKernelMod(kernel_mod_ptr, ret_node.get());
  return ret_node;
}

CNodePtr BuildToRemoteNode(const KernelGraphPtr &kernel_graph, const AnfNodePtr &data_node) {
  return BuildCopyNode(kernel_graph, data_node, true);
}

CNodePtr BuildToDeviceNode(const KernelGraphPtr &kernel_graph, const AnfNodePtr &data_node) {
  return BuildCopyNode(kernel_graph, data_node, false);
}

CNodePtr BuildFreeDeviceNode(const KernelGraphPtr &kernel_graph, const AnfNodePtr &data_node) {
  auto prim = std::make_shared<Primitive>(prim::kPrimFreeDevice->name());
  auto depend_node = kernel_graph->NewValueNode(MakeValue(false));
  depend_node->set_abstract(std::make_shared<abstract::AbstractScalar>(false));
  auto ret_node = kernel_graph->NewCNode({NewValueNode(prim), data_node, depend_node, depend_node});
  ret_node->set_abstract(std::make_shared<abstract::AbstractScalar>(true));
  device::ascend::GenerateKernelBuildInfo(ret_node, RT_KERNEL);
  auto kernel_mod_ptr = kernel::RtOpBuild(ret_node);
  MS_EXCEPTION_IF_NULL(kernel_mod_ptr);
  AnfAlgo::SetKernelMod(kernel_mod_ptr, ret_node.get());
  return ret_node;
}

bool IsValidOffloadNode(const UserInfo &user_info, bool offload_activation, bool offload_grad) {
  auto node = user_info.first.first;
  MS_EXCEPTION_IF_NULL(node);
  if (!AnfUtils::IsRealKernel(node)) {
    return false;
  }
  const auto &scope = node->fullname_with_scope();
  const std::string activation_prefix = "Default";
  const std::string gradient_prefix = "Gradient";
  if (!offload_activation && scope.compare(0, activation_prefix.length(), activation_prefix) == 0) {
    return false;
  }
  if (!offload_grad && scope.compare(0, gradient_prefix.length(), gradient_prefix) == 0) {
    return false;
  }
  // todo: 临时规避节点。
  if (IsOneOfPrimitiveCNode(node, {prim::kPrimMoveTo, prim::kPrimTransposeExtView, prim::kPrimTensorMove,
                                   prim::kPrimConditionSwitch, prim::kPrimOneHot})) {
    return false;
  }
  // todo: 临时规避，可以尝试去掉
  if (AnfAlgo::GetOutputTensorMemSize(node, user_info.first.second) < 10000) {
    return false;
  }
  if (std::any_of(user_info.second.begin(), user_info.second.end(), [](const auto &e) {
    return IsPrimitiveCNode(e.first, prim::kPrimCopyToRemote);
  })) {
    return false;
  }
  return true;
}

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
      auto iter = std::find_if(user_info_list.begin(), user_info_list.end(), [&cur_kernel_with_index](const auto &e) {
        return cur_kernel_with_index == e.first;
      });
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

AbsoluteDistanceList GenerateAbsoluteDistanceList(const UserInfo &user_info, const CNodePtrList &execution_order) {
  auto node = user_info.first.first;
  auto node_iter = std::find(execution_order.begin(), execution_order.end(), node);
  MS_EXCEPTION_IF_CHECK_FAIL(node_iter != execution_order.end(), "Failed to find node in execution order.");
  auto node_distance = std::distance(execution_order.begin(), node_iter);
  AbsoluteDistanceList absolute_distance_list{AbsoluteDistance{user_info.first, node_distance}};
  const auto &node_users = user_info.second;
  for (const auto &node_user : node_users) {
    auto user_node = node_user.first;
    auto node_user_iter = std::find(execution_order.begin(), execution_order.end(), user_node);
    if (node_user_iter == execution_order.end()) {
      MS_LOG(ERROR) << "Failed to find in executor for user node: " << user_node->DebugString() << ", node is "
                    << node->DebugString();
      continue;
    }
    size_t absolute_distance = std::distance(execution_order.begin(), node_user_iter);
    (void)absolute_distance_list.emplace_back(AbsoluteDistance{node_user, absolute_distance});
  }
  std::sort(absolute_distance_list.begin(), absolute_distance_list.end(), [](const auto &e1, const auto &e2) {
    return e1.second < e2.second;
  });
  return absolute_distance_list;
}

RelativeDistanceList GenerateRelativeDistanceList(const AbsoluteDistanceList &absolute_distance_list) {
  RelativeDistanceList relative_distance_list;
  for (size_t i = 1; i < absolute_distance_list.size(); ++i) {
    std::pair<KernelWithIndex, KernelWithIndex> current_node_pairs{absolute_distance_list[i - 1].first,
                                                                   absolute_distance_list[i].first};
    int current_distance = absolute_distance_list[i].second - absolute_distance_list[i - 1].second;
    (void)relative_distance_list.emplace_back(RelativeDistance{current_node_pairs, IntToSize(current_distance)});
  }
  return relative_distance_list;
}

ReplaceInfoList GenerateReplaceInfoList(const RelativeDistanceList &relative_distance_list) {
  static int select_distance = std::stoi(common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_SELECT_DISTANCE"));
  std::vector<bool> need_offload;
  for (const auto &cur_distance_element : relative_distance_list) {
    (void)need_offload.emplace_back(((int)cur_distance_element.second > select_distance));
  }
  ReplaceInfoList replace_info_list;
  if (!std::any_of(need_offload.begin(), need_offload.end(), [](bool offload) { return offload; })) {
    return replace_info_list;
  }
  // With input:
  // relative_distance_list: (((node1, node2), distance1), ((node2, node3), distance2), ((node3, node4), distance3))
  // need_offload: (False, True, False)
  // generate replace distance info:
  // ((node2, (node3, node4)), )
  for (size_t i = 0; i < relative_distance_list.size(); ++i) {
    const auto &new_need_change_node = relative_distance_list[i].first.second;
    if (need_offload[i]) {
      const auto &upper_bound = relative_distance_list[i].first.first;
      std::vector<KernelWithIndex> need_change_nodes{new_need_change_node};
      replace_info_list.emplace_back(ReplaceInfo(upper_bound, need_change_nodes));
      continue;
    }
    if (replace_info_list.empty()) {
      continue;
    }
    (void)replace_info_list.back().second.emplace_back(new_need_change_node);
  }
  MS_EXCEPTION_IF_CHECK_FAIL(!replace_info_list.empty(), "Replace info list should not be empty");
  return replace_info_list;
}

std::optional<OffloadInfo> GenerateOffloadInfo(const UserInfo &user_info, const CNodePtrList &execution_order,
                                               bool offload_activation, bool offload_grad) {
  if (!IsValidOffloadNode(user_info, offload_activation, offload_grad)) {
    return std::nullopt;
  }
  const auto &absolute_distance_list = GenerateAbsoluteDistanceList(user_info, execution_order);
  if (absolute_distance_list.size() == 1) {
    return std::nullopt;
  }
  const auto &relative_distance_list = GenerateRelativeDistanceList(absolute_distance_list);
  const auto &replace_info_list = GenerateReplaceInfoList(relative_distance_list);
  if (replace_info_list.empty()) {
    return std::nullopt;
  }
  return OffloadInfo{user_info.first, replace_info_list};
}

OffloadInfoList GenerateOffloadInfoList(const KernelGraphPtr &kernel_graph, const UserInfoList& user_info_list) {
  const auto &execution_order = kernel_graph->execution_order();
  OffloadInfoList offload_info_list;
  bool offload_activation = NeedOffloadActivation(kernel_graph);
  bool offload_grad = NeedOffloadGrad(kernel_graph);
  for (const auto &cur_user_info : user_info_list) {
    const auto &offload_info_opt =
      GenerateOffloadInfo(cur_user_info, execution_order, offload_activation, offload_grad);
    if (!offload_info_opt.has_value()) {
      continue;
    }
    const auto &offload_info = offload_info_opt.value();
    (void)offload_info_list.emplace_back(offload_info);
  }
  return offload_info_list;
}

void ChangeExecutionOrderByOffloadInfo(const OffloadInfo &offload_info, const std::vector<KernelWithIndex> &outputs,
                                       const KernelGraphPtr &kernel_graph, const UserInfoList& user_info_list,
                                       CNodePtrList &new_execution_order) {
  const auto &data_node_info = offload_info.first;
  auto data_node = data_node_info.first;
  auto data_node_abstract = data_node->abstract();
  MS_EXCEPTION_IF_NULL(data_node_abstract);
  if (!data_node_abstract->isa<abstract::AbstractTensor>()) {
    if (!data_node_abstract->isa<abstract::AbstractTuple>()) {
      MS_LOG(EXCEPTION) << "Found non-except abstract for node " << data_node->fullname_with_scope()
                        << " with abstract: " << data_node_abstract->ToString();
    }
    auto index_node = kernel_graph->NewValueNode(MakeValue(int64_t(data_node_info.second)));
    index_node->set_abstract(std::make_shared<abstract::AbstractScalar>(int64_t(data_node_info.second)));
    data_node = kernel_graph->NewCNode(
      {NewValueNode(std::make_shared<Primitive>(prim::kPrimTupleGetItem->name())), data_node, index_node});
    data_node->set_abstract(data_node_abstract->cast<abstract::AbstractTuplePtr>()->elements()[data_node_info.second]);
  }
  auto to_remote_node = BuildToRemoteNode(kernel_graph, data_node);
  for (const auto &cur_replace_info : offload_info.second) {
    auto to_device_node = BuildToDeviceNode(kernel_graph, to_remote_node);
    auto upper_bound_node = cur_replace_info.first.first;
    const auto &change_nodes_infos = cur_replace_info.second;
    MS_EXCEPTION_IF_CHECK_FAIL(!change_nodes_infos.empty(), "change_nodes should not be empty");
    for (const auto &change_node_info : change_nodes_infos) {
      auto change_node = change_node_info.first->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(change_node);
      size_t index = change_node_info.second;
      MS_EXCEPTION_IF_CHECK_FAIL(index >= 0, "fail to found index.");
      change_node->set_input(index, to_device_node);
    }
    auto position = std::find(new_execution_order.begin(), new_execution_order.end(), change_nodes_infos[0].first);
    new_execution_order.insert(position, to_device_node);
  }
  bool is_output = std::any_of(outputs.begin(), outputs.end(), [&data_node](const auto &e) {
    return e.first == data_node;
  });
  if (is_output) {
    auto output = kernel_graph->output()->cast<CNodePtr>();
    MS_EXCEPTION_IF_CHECK_FAIL(IsPrimitiveCNode(output, prim::kPrimMakeTuple), "output not make tuple");
    int index = -1;
    for (size_t i = 1; i < output->inputs().size(); ++i) {
      if (output->input(i) == data_node) {
        index = SizeToInt(i);
        break;
      }
    }
    MS_EXCEPTION_IF_CHECK_FAIL(index > 0, "Fail to find index");
    auto to_device_node = BuildToDeviceNode(kernel_graph, to_remote_node);
    output->set_input(IntToSize(index), to_device_node);
    new_execution_order.emplace_back(to_device_node);
  }
  auto data_iter = std::find(new_execution_order.begin(), new_execution_order.end(), data_node_info.first);
  MS_EXCEPTION_IF_CHECK_FAIL(data_iter != new_execution_order.end(), "Fail to find node in execution order.");
  new_execution_order.insert(data_iter + 1, to_remote_node);
}

std::vector<std::string> GetBlackList() {
  const auto &input = common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_BLACK_LIST");
  std::vector<std::string> result;
  std::istringstream iss(input);
  std::string token;
  while (std::getline(iss, token, ';')) {
    size_t start = token.find_first_not_of(" \t\r\n");
    size_t end = token.find_last_not_of(" \t\r\n");
    if (start != std::string::npos && end != std::string::npos) {
      result.push_back(token.substr(start, end - start + 1));
    } else {
      result.push_back("");
    }
  }
  return result;
}

std::optional<AnfNodePtr> FindLastRealUser(const AnfNodePtr &node, const UserInfoList& user_info_list) {
  int64_t output_index = 0;
  if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
    auto cnode = node->cast<CNodePtr>();
    constexpr size_t index_pos = 2;
    auto index_value_node = cnode->input(index_pos)->cast<ValueNodePtr>();
    output_index = GetValue<int64_t>(index_value_node->value());
  }
  auto node_iter = std::find_if(user_info_list.begin(), user_info_list.end(),
                                [&node, output_index](const auto &e) {
                                  return e.first.first == node && (int64_t)e.first.second == output_index;
                                });
  if (node_iter == user_info_list.end()) {
    return std::nullopt;
  }
  const auto &node_users = node_iter->second;
  for (size_t i = node_users.size() - 1; i >= 0; --i) {
    auto cur_node_user = node_users[i].first;
    if (!IsPrimitiveCNode(cur_node_user, prim::kPrimCopyToRemote)) {
      return cur_node_user;
    }
  }
  return std::nullopt;
}
}  // namespace

void AutoBuildExecutionOrderWithRemoteMemoryNode(const KernelGraphPtr &kernel_graph) {
  if (!NeedOffload(kernel_graph)) {
    return;
  }
  const auto &user_info_list = CollectAllNodeUsers(kernel_graph->execution_order());
  const auto &offload_info_list = GenerateOffloadInfoList(kernel_graph, user_info_list);
  MS_LOG(INFO) << "offload_info_list size: " << offload_info_list.size();

  const auto &outputs = common::AnfAlgo::GetAllOutputWithIndex(kernel_graph->output());
  CNodePtrList new_execution_order = kernel_graph->execution_order();
  static int offload_total_number = std::stoi(common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_SELECT_ACTIVATION_NUM"));
  int current_offload_number = 0;
  const auto &black_list = GetBlackList();
  for (const auto &offload_info : offload_info_list) {
    current_offload_number++;
    if (current_offload_number >= offload_total_number) {
      break;
    }
    const auto &cur_name = offload_info.first.first->fullname_with_scope();
    if (std::any_of(black_list.begin(), black_list.end(), [&cur_name](const auto &e) { return e == cur_name; })) {
      continue;
    }
    ChangeExecutionOrderByOffloadInfo(offload_info, outputs, kernel_graph, user_info_list, new_execution_order);
  }

  const auto &new_user_info_list = CollectAllNodeUsers(new_execution_order);
  for (const auto &node : new_execution_order) {
    if (!IsPrimitiveCNode(node, prim::kPrimCopyToRemote)) {
      continue;
    }
    constexpr size_t data_index = 1;
    auto data_node = node->input(data_index);
    auto data_node_last_user = FindLastRealUser(data_node, new_user_info_list);
    if (!data_node_last_user.has_value()) {
      auto node_iter = std::find(new_execution_order.begin(), new_execution_order.end(), node);
      MS_EXCEPTION_IF_CHECK_FAIL(node_iter != new_execution_order.end(), "Find node in order failed.");
      auto free_device_node = BuildFreeDeviceNode(kernel_graph, data_node);
      new_execution_order.insert(node_iter + 1, free_device_node);
      continue;
    }
    auto last_node_user = data_node_last_user.value();
    auto last_node_user_iter = std::find(new_execution_order.begin(), new_execution_order.end(), last_node_user);
    MS_EXCEPTION_IF_CHECK_FAIL(last_node_user_iter != new_execution_order.end(), "Find last user in order failed.");
    auto free_device_node = BuildFreeDeviceNode(kernel_graph, data_node);
    new_execution_order.insert(last_node_user_iter + 1, free_device_node);
    MS_LOG(INFO) << "Add FreeDevice node for data node: " << data_node->fullname_with_scope();
  }
  kernel_graph->set_execution_order(new_execution_order);
}

void AdjustExecutionOrderWithRemoteMemoryNode(const KernelGraphPtr &kernel_graph) {
  const auto &nodes = kernel_graph->execution_order();
  static int prefetch_distance = std::stoi(common::GetEnv("MS_DEV_ENABLE_REMOTE_MEMORY_PREFETCH_DISTANCE"));
  CNodePtrList new_execution_order{};
  for (const auto &node : nodes) {
    if (IsPrimitiveCNode(node, prim::kPrimCopyToDevice)) {
      auto cnode = node->cast<CNodePtr>();
      auto data_node = cnode->input(1);
      if (data_node->isa<CNode>() && !IsPrimitiveCNode(data_node, prim::kPrimCopyToRemote)) {
        MS_LOG(EXCEPTION) << "Unexpected data cnode " << data_node->DebugString();
      }
      if (new_execution_order.empty()) {
        (void)new_execution_order.emplace_back(node);
        continue;
      }
      size_t upper_bound_index = 0;
      if (data_node->isa<CNode>()) {
        auto upper_bound_iter = std::find(new_execution_order.begin(), new_execution_order.end(), data_node);
        MS_EXCEPTION_IF_CHECK_FAIL(upper_bound_iter != new_execution_order.end(), "Fail to find data node");
        upper_bound_index = std::distance(new_execution_order.begin(), upper_bound_iter) + 1;
      }
      auto data_size = AnfAlgo::GetOutputTensorMemSize(node, 0);
      MS_LOG(INFO) << "For node with size: " << data_size << ", upper bound index: " << upper_bound_index
                   << ", lower bound index: " << (new_execution_order.size() - 1);
      if (node->has_user_data("prefetch_distance")) {
        size_t custom_prefetch_distance = *(node->user_data<size_t>("prefetch_distance"));
        if (new_execution_order.size() - 1 - custom_prefetch_distance <= upper_bound_index) {
          MS_LOG(EXCEPTION) << "Prefetch distance is too large";
        }
        (void)new_execution_order.insert(
          new_execution_order.begin() + new_execution_order.size() - 1 - custom_prefetch_distance, node);
      } else {
        (void)new_execution_order.insert(
          new_execution_order.begin() + new_execution_order.size() - 1 - prefetch_distance, node);
      }
      continue;
    }
    (void)new_execution_order.emplace_back(node);
  }
  kernel_graph->set_execution_order(new_execution_order);
}

void AddEventToRemoteMemoryOps(const KernelGraphPtr &kernel_graph) {
  if (!NeedOffload(kernel_graph)) {
    return;
  }
  CNodePtrList new_execution_order{};
  const auto &all_node_users = CollectAllNodeUsers(kernel_graph->execution_order());
  for (const CNodePtr &node : kernel_graph->execution_order()) {
    if (!IsPrimitiveCNode(node, prim::kPrimFreeDevice)) {
      (void)new_execution_order.emplace_back(node);
      continue;
    }
    auto data_node = node->input(1);
    auto data_node_user_iter = std::find_if(all_node_users.begin(), all_node_users.end(),
                                            [&data_node](const auto &e) {
                                              return e.first.first == data_node;
                                            });
    if (data_node_user_iter == all_node_users.end()) {
      (void)new_execution_order.emplace_back(node);
      continue;
    }
    const auto &data_node_users = data_node_user_iter->second;
    auto last_user_node = data_node_users[data_node_users.size() - 1].first;

    auto process_stream_id = 0;
    auto wait_stream_id = AnfAlgo::GetStreamId(node);
    const auto &send_recv_pair =
      AclStreamAssign::GetInstance().CreateSendReceive(NOT_NULL(kernel_graph), process_stream_id, wait_stream_id);
    (void)new_execution_order.emplace_back(send_recv_pair.second);
    (void)new_execution_order.emplace_back(node);
    auto last_user_iter = std::find(new_execution_order.begin(), new_execution_order.end(), last_user_node);
    MS_EXCEPTION_IF_CHECK_FAIL(last_user_iter != new_execution_order.end(), "Fail to find last user.");
    (void)new_execution_order.insert(last_user_iter + 1, send_recv_pair.first);
  }
  kernel_graph->set_execution_order(new_execution_order);
}

void AdjustExecutionOrderForRemoteMemoryOps(const KernelGraphPtr &kernel_graph) {
  CNodePtrList new_execution_order{};
  const auto &all_node_users = CollectAllNodeUsers(kernel_graph->execution_order());
  for (const auto node : kernel_graph->execution_order()) {
    if (IsPrimitiveCNode(node, prim::kPrimCopyToDevice)) {
      continue;
    }
    if (IsPrimitiveCNode(node, prim::kPrimCopyToRemote)) {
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
      if (std::find(new_execution_order.begin(), new_execution_order.end(), node) != new_execution_order.end()) {
        continue;
      }
      (void)new_execution_order.emplace_back(input->cast<CNodePtr>());
    }
    (void)new_execution_order.emplace_back(node);
  }
  kernel_graph->set_execution_order(new_execution_order);
}
}  // namespace remote_memory
}  // namespace mindspore