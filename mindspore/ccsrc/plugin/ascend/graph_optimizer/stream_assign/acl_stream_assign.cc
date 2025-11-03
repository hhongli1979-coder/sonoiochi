
/**
 * Copyright 2023-2025 Huawei Technologies Co., Ltd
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
#include "plugin/ascend/graph_optimizer/stream_assign/acl_stream_assign.h"
#include <algorithm>
#include <fstream>
#include <unordered_set>
#include <utility>
#include <set>
#include <tuple>

#include "include/backend/anf_runtime_algorithm.h"
#include "include/backend/optimizer/helper.h"
#include "include/utils/anfalgo.h"
#include "include/utils/parallel_context.h"
#include "include/utils/utils.h"
#include "include/runtime/utils/runtime_conf/runtime_env.h"
#include "ir/anf.h"
#include "mindspore/ops/op_def/ascend_op_name.h"
#include "mindspore/ops/op_def/framework_op_name.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "utils/ms_utils.h"
#include "include/common/debug/common.h"
#include "utils/file_utils.h"
#include "frontend/jit/ps/graph_circle_handler.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ccsrc/utils/ir_dump/anf_ir_dump.h"

using mindspore::tensor::Tensor;

namespace mindspore {
namespace device {
namespace ascend {
namespace {
void SetForSwitchInline(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &send_cnode,
                        const CNodePtr &recv_cnode, const AnfNodePtr &pre_node, const AnfNodePtr &next_node) {
  if (pre_node == nullptr || next_node == nullptr) {
    return;
  }
  std::string branch_name = "";
  const auto &node_before_iter = kernel_graph->inline_sub_graph_kernels().find(pre_node);
  if (node_before_iter != kernel_graph->inline_sub_graph_kernels().end()) {
    branch_name = node_before_iter->second;
  } else {
    const auto &node_after_iter = kernel_graph->inline_sub_graph_kernels().find(next_node);
    if (node_after_iter != kernel_graph->inline_sub_graph_kernels().end()) {
      branch_name = node_after_iter->second;
    }
  }
  if (branch_name == "") {
    return;
  }
  kernel_graph->AddInlineSubgraphKernel(send_cnode, branch_name);
  MS_LOG(DEBUG) << "Add inline subgraph send kernel:" << send_cnode->fullname_with_scope()
                << " by before send node:" << pre_node->fullname_with_scope() << " branch name:" << branch_name
                << " for kernel graph:" << kernel_graph->ToString();

  kernel_graph->AddInlineSubgraphKernel(recv_cnode, branch_name);
  MS_LOG(DEBUG) << "Add inline subgraph recv kernel:" << recv_cnode->fullname_with_scope()
                << " by after receive node:" << next_node->fullname_with_scope() << " branch name:" << branch_name
                << " for kernel graph:" << kernel_graph->ToString();
}

void AddStreamIdForCommunicationOp(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  AnfAlgo::SetStreamId(kWorldGroupStreamIndex, node.get());
  common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(kWorldGroupStreamIndex), node);
}

void AssignStreamForMoveTo(const AnfNodePtr &node) {
  const auto &dst_str = common::AnfAlgo::GetMoveToDstStr(node);
  if (dst_str == kToCpu) {
    auto copy_out_stream = AscendStreamMng::GetInstance().GetCopyOutStream();
    size_t copy_out_stream_id;
    if (copy_out_stream == nullptr) {
      AscendStreamMng::GetInstance().CreateStream(&copy_out_stream_id);
      MS_LOG(INFO) << "Create ascend copy out stream, stream id: " << copy_out_stream_id;
      copy_out_stream = AscendStreamMng::GetInstance().GetStream(copy_out_stream_id);
      AscendStreamMng::GetInstance().SetCopyOutStream(copy_out_stream);
    }
    copy_out_stream_id = AscendStreamMng::GetInstance().GetStreamId(copy_out_stream);
    AnfAlgo::SetStreamId(copy_out_stream_id, node.get());
    common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(copy_out_stream_id), node);
  } else if (dst_str == kToNpu) {
    auto copy_in_stream = AscendStreamMng::GetInstance().GetCopyInStream();
    size_t copy_in_stream_id;
    if (copy_in_stream == nullptr) {
      AscendStreamMng::GetInstance().CreateStream(&copy_in_stream_id);
      MS_LOG(INFO) << "Create ascend copy in stream, stream id: " << copy_in_stream_id;
      copy_in_stream = AscendStreamMng::GetInstance().GetStream(copy_in_stream_id);
      AscendStreamMng::GetInstance().SetCopyInStream(copy_in_stream);
    }
    copy_in_stream_id = AscendStreamMng::GetInstance().GetStreamId(copy_in_stream);
    AnfAlgo::SetStreamId(copy_in_stream_id, node.get());
    common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(copy_in_stream_id), node);
  } else {
    MS_LOG(EXCEPTION) << "Get error MoveTo dst string: " << dst_str;
  }
}

bool IsBwOp(CNodePtr cnode){
  if (cnode->HasAttr("is_bp")){
    MS_LOG(ERROR)<<"has is_bp";
    if (GetValue<bool>(cnode->GetAttr("is_bp")) == true){
      MS_LOG(ERROR)<<"has is_bp "<<GetValue<bool>(cnode->GetAttr("is_bp"));
      return true;
    }
  }
  return false;
}

bool IsValidNode(CNodePtr cur_node, CNodePtr next_node, std::unordered_set<CNodePtr> &visited){
  bool flag = false;
  if (next_node && visited.find(next_node) == visited.end()){
    flag = true;
  }
  if (!IsBwOp(next_node)){
    MS_LOG(ERROR) << "next node is not a bw op: "<<next_node->fullname_with_scope()<<next_node->DebugString();
    return false;
  }
  MS_LOG(ERROR)<<"cur node is a valid node 1111111111"<<cur_node->fullname_with_scope();
  if (next_node->fullname_with_scope().find("Depend")!=std::string::npos){
    MS_LOG(ERROR)<<"IsValidNode 111111111111";
    MS_LOG(ERROR)<<"IsValidNode next_node scope name: "<<next_node->fullname_with_scope()<<next_node->DebugString();
    auto input1 = next_node->input(1);
    MS_LOG(ERROR)<<"111111111111111111111";
    MS_LOG(ERROR)<<"input1: "<<input1;
    if (IsValueNode<Tensor>(input1)){
      MS_LOG(ERROR)<<"input1 is a tensor node"<<input1;
      return false;
    }
    auto input1_cnode = input1->cast<CNodePtr>();

    MS_LOG(ERROR)<<"IsValidNode pre_node debug string: "<<input1_cnode->DebugString();
    MS_LOG(ERROR)<<"IsValidNode pre_node scope name: "<<input1_cnode->fullname_with_scope();
//    MS_LOG(ERROR)<<"IsValidNode pre_node debug string: "<<input1_cnode->DebugString();
    if (input1->cast<CNodePtr>()->fullname_with_scope() != cur_node->fullname_with_scope()){
      MS_LOG(ERROR)<<"IsValidNode 3333333333333333333333";
      return false;
    }
  }
  return flag;
}

void BFS(CNodePtr start, const NodeUsersMap node_users, int value){
  std::vector<CNodePtr>stack;
  stack.push_back(start);
  std::unordered_set<CNodePtr> visited;
  visited.insert(start);
  auto prim = GetCNodePrimitive(start);
  auto attrs = prim->attrs();
  MS_LOG(ERROR)<<"---------------------";
  for (auto i=attrs.begin();i!=attrs.end();i++){
    MS_LOG(ERROR)<<i->first<<": "<<i->second;
  }
  MS_LOG(ERROR)<<"---------------------";
  auto cnode_attrs = start->attrs();

  MS_LOG(ERROR)<<"-------------------------------";
  while (!stack.empty()){
    CNodePtr current = stack.back();
    stack.pop_back();
    MS_LOG(ERROR)<<"000000000000here current node is: "<<current->DebugString();
    if (IsPrimitiveCNode(current, prim::kPrimConcat)){
      continue;
    }
    current->AddAttr("compute_stream", MakeValue<size_t>(value));
    MS_LOG(ERROR)<<"11111111111111 SET COMPUTE STREAM"+std::to_string(value)+" For node: "+current->DebugString()<<current->fullname_with_scope();
    for(auto &output: node_users.at(current)){
      auto next_node = output.first->cast<CNodePtr>();
      MS_LOG(ERROR)<<"22222222222222next node is here1 "<<next_node->DebugString()<<next_node->fullname_with_scope();

      if (IsValidNode(current, next_node, visited)){
        visited.insert(next_node);
        stack.push_back(next_node);
      }
    }
  }
  MS_LOG(ERROR)<<"-------------------------------";
}

bool IsTargetBwNode(CNodePtr cnode, mindspore::HashMap<std::string, CNodePtr> &forward_nodes_map){
  MS_LOG(ERROR)<<"start to check IsTrgetBwNode";
  MS_LOG(ERROR)<<"CNODE:"<<cnode->fullname_with_scope()<<cnode->DebugString();
  if (!IsPrimitiveCNode(cnode, prim::kPrimSplit)) return false;
  if (cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId)){
    auto forward_node_unique_id = GetValue<std::string>(cnode->GetPrimalAttr(kPrimalAttrForwardUniqueId));
    if (forward_nodes_map.find(forward_node_unique_id) != forward_nodes_map.end()){
      return true;
    }
  }
  return false;
}

auto const kEnableInterleave = "enable_interleave";
FuncGraphManagerPtr GetManager(const FuncGraphPtr &cur_graph) {
 auto mng = cur_graph->manager();
 if (mng == nullptr) {
   auto manager = MakeManager({cur_graph}, false);
   MS_EXCEPTION_IF_NULL(manager);
   manager->AddFuncGraph(cur_graph);
   cur_graph->set_manager(manager);
   mng = manager;
 }
 return mng;
}
void LabelStream(const FuncGraphPtr &cur_graph, mindspore::HashMap<std::string, CNodePtr> &forward_nodes_map) {
  auto mng = GetManager(cur_graph);
  auto &node_users = mng->node_users();

  auto order_cnodes = cur_graph->GetOrderedCnodes();
  CNodePtrList order_cnode_list(order_cnodes.cbegin(), order_cnodes.cend());
  for (size_t idx=0; idx < order_cnode_list.size();idx++){
    auto cnode = order_cnode_list[idx];
    auto prim = common::AnfAlgo::GetCNodePrimitive(cnode);
    if (prim->HasAttr(kEnableInterleave)) {
      auto node_unique_id = GetValue<std::string>(cnode->GetPrimalAttr(kPrimalAttrUniqueId));
      forward_nodes_map[node_unique_id] = cnode;
    }

    if (IsTargetBwNode(cnode, forward_nodes_map)){
      auto concat_outputs = node_users.at(cnode);
      if (concat_outputs.size()!=2) throw "output should be 2 bug got " + concat_outputs.size();
      int value = 1;
      for (auto output:concat_outputs) {
        MS_LOG(ERROR)<<"output node is: "<<output.first->cast<CNodePtr>()->fullname_with_scope();
        BFS(output.first->cast<CNodePtr>(), node_users, value);
        value++;
      }
    }
  }
}
void AddStreamIdByGroup(const AnfNodePtr &node, DeviceResManager *device_res_manager) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    MS_LOG(EXCEPTION) << "Node is not a cnode: " << node->DebugString();
  }
  auto cnode = node->cast<CNodePtr>();
  if (!common::AnfAlgo::HasNodeAttr(kAttrGroup, cnode)) {
    if (IsPrimitiveCNode(node, prim::kPrimMoveTo) || IsPrimitiveCNode(node, prim::kPrimMoveAssign)) {
      AssignStreamForMoveTo(node);
    } else {
//      AnfAlgo::SetStreamId(kDefaultStreamIndex, node.get());
//      common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(kDefaultStreamIndex), node);
      bool flag = false;
      auto stream = kDefaultStreamIndex;

      auto prim = GetCNodePrimitive(cnode);
      auto attrs = prim->attrs();
//      for (auto pair:attrs){
//        if (pair.first == "compute_stream"){
//          flag = true;
//          if (GetValue<int64_t>(pair.second)==1){
//            stream = kCubeStreamIndex;
//          }else{
//            stream = kCube2StreamIndex;
//          }
//          MS_LOG(ERROR)<<"444444444444444 CNODE: "<<stream;
//          break;
//        }
//      }
      if (cnode->HasAttr("compute_stream")){
        flag = true;
        if (GetValue<uint64_t>(cnode->GetAttr("compute_stream") == 1)){
          stream = kCubeStreamIndex;
        }else{
          stream = kCube2StreamIndex;
          }
      }
      if (common::GetEnv("MS_ENABLE_CUBE_VECTOR_PARALLEL") == "1" && flag){
        AnfAlgo::SetStreamId(stream, node.get());
        common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(stream), node);
        MS_LOG(ERROR)<<"set stream id for node: "<<node->fullname_with_scope()<<stream;
      }else{
        AnfAlgo::SetStreamId(kDefaultStreamIndex, node.get());
        common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(kDefaultStreamIndex), node);
      }
    }
  } else if (common::AnfAlgo::IsLcclCommunicationOp(cnode)) {
    AnfAlgo::SetStreamId(kDefaultStreamIndex, node.get());
    common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(kDefaultStreamIndex), node);
    MS_LOG(INFO) << "Set stream id by default for node " << node->fullname_with_scope()
                 << ", because it is an LCCL operator.";
  } else {
    auto prim = GetCNodePrimitive(cnode);
    MS_EXCEPTION_IF_NULL(prim);
    auto group_value = prim->GetAttr(kAttrGroup);
    if (group_value == nullptr) {
      MS_LOG(EXCEPTION) << "Group value is nullptr, node: " << node->fullname_with_scope();
    }
    if (group_value->isa<StringImm>()) {
      auto group_name = common::AnfAlgo::GetNodeAttr<std::string>(cnode, kAttrGroup);
      size_t comm_stream_id = device_res_manager->GetCommunicationStreamIDByGroup(group_name);
      AnfAlgo::SetStreamId(comm_stream_id, node.get());
      common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(comm_stream_id), node);
      MS_LOG(INFO) << "Set stream id by group " << comm_stream_id << " for node " << node->fullname_with_scope()
                   << ", group: " << group_name;
    } else {
      AnfAlgo::SetStreamId(kDefaultStreamIndex, node.get());
      common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(kDefaultStreamIndex), node);
      MS_LOG(INFO) << "Set stream id by default for node " << node->fullname_with_scope() << ", because group value is "
                   << group_value->ToString();
    }
  }
}
}  // namespace

void AclStreamAssign::AssignStream(
  const NotNull<KernelGraphPtr> &kernel_graph,
  const std::vector<std::pair<CNodePtr, std::tuple<char, size_t, size_t, size_t>>> &mock_exec_order,
  DeviceResManager *device_res_manager) {
  auto kernels = kernel_graph->execution_order();
  mindspore::HashMap<std::string, CNodePtr> forward_nodes_map;
  mindspore::HashMap<std::string, CNodePtr> grad_forward_nodes_map;
  LabelStream(kernel_graph->cast<FuncGraphPtr>(), forward_nodes_map);
  DumpIR("111111exe", kernel_graph->cast<KernelGraphPtr>());
  if (kernels.empty()) {
    return;
  }
  if (kernel_graph->is_from_single_op()) {
    MS_LOG(INFO) << "Not stream assign when pynative forward.";
    return;
  }
  uint32_t max_stream_id = kDefaultStreamIndex;
  for (const auto &node : kernels) {
    if (AnfAlgo::IsKernelSelectBackoffOp(node)) {
      continue;
    }
    auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(node);
    // for runtime speed up
    bool input_multi_graph_safe = true;
    for (size_t i = 0; i < input_tensor_num; i++) {
      auto input_node = node->input(i + 1);
      MS_EXCEPTION_IF_NULL(input_node);
      auto kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
      auto real_input = kernel_with_index.first;
      // input from other graph
      if (real_input->isa<Parameter>()) {
        input_multi_graph_safe = false;
      }
    }
    if (input_multi_graph_safe) {
      node->AddAttr(kAttrInputMultiStreamSafe, MakeValue(true));
    }
    auto parallel_context = parallel::ParallelContext::GetInstance();
    MS_EXCEPTION_IF_NULL(parallel_context);
    if (runtime::IsEnableRuntimeConfig(runtime::kRuntimeMultiStream)) {
      // multi_stream:true, all communication op use the same communication stream.
      MS_LOG(INFO) << "Set stream id by no group for node " << node->fullname_with_scope();
      if (common::AnfAlgo::IsCommunicationOp(node) && !common::AnfAlgo::IsLcclCommunicationOp(node)) {
        AddStreamIdForCommunicationOp(node);
      } else if (IsPrimitiveCNode(node, prim::kPrimMoveTo)) {
        AssignStreamForMoveTo(node);
      } else {
        AnfAlgo::SetStreamId(kDefaultStreamIndex, node.get());
        common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(kDefaultStreamIndex), node);
      }
    } else {
      // Default scene, multi_stream:group, all communication op use the communication stream by group
      MS_LOG(INFO) << "Set stream id by group for node " << node->fullname_with_scope();
      AddStreamIdByGroup(node, device_res_manager);
    }
    max_stream_id = std::max(max_stream_id, AnfAlgo::GetStreamId(node));
  }
  kernel_graph->set_enable_multi_stream(max_stream_id != kDefaultStreamIndex);

  for (size_t i = 1; i < kernels.size(); ++i) {
    if (common::AnfAlgo::GetCNodeName(kernels[i - 1]) == kMemSetOpName) {
      auto stream_id = AnfAlgo::GetStreamId(kernels[i]);
      AnfAlgo::SetStreamId(stream_id, kernels[i - 1].get());
      common::AnfAlgo::SetNodeAttr(kAttrStreamId, MakeValue(stream_id), kernels[i - 1]);
    }
  }
  InsertEventForNonTaskSink(kernel_graph, mock_exec_order);
}

void AclStreamAssign::CreateEvent(const NotNull<KernelGraphPtr> &kernel_graph) {
  std::map<uint32_t, CNodePtr> event_send_map;
  std::map<uint32_t, CNodePtr> event_recv_map;
  auto nodes = kernel_graph->execution_order();
  for (auto &node : nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto name = common::AnfAlgo::GetCNodeName(node);
    if (name == kStreamRecvOpName) {
      auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
      event_recv_map[event_id] = node;
    }
    if (name == kStreamSendOpName) {
      auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
      event_send_map[event_id] = node;
    }
  }
  auto &resource_manager = AscendStreamMng::GetInstance();
  for (auto iter : event_send_map) {
    auto event = resource_manager.ApplyRtEvent();
    auto send_node = iter.second;
    common::AnfAlgo::SetNodeAttr(kAttrRecordEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), send_node);
    auto recv_node = event_recv_map.find(iter.first)->second;
    common::AnfAlgo::SetNodeAttr(kAttrWaitEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), recv_node);
  }
}

void AclStreamAssign::GenKernelIoExecInfoMap(
  const NotNull<KernelGraphPtr> &kernel_graph,
  mindspore::HashMap<CNodePtr, NodeIoExecInfoPtr> *kernel_io_exec_info_map) const {
  auto &exec_kernels = kernel_graph->execution_order();
  for (size_t i = 0; i < exec_kernels.size(); ++i) {
    auto &process_kernel = exec_kernels[i];
    MS_EXCEPTION_IF_NULL(process_kernel);
    auto process_exec_info = std::make_shared<NodeExecInfo>();
    MS_EXCEPTION_IF_NULL(process_exec_info);
    process_exec_info->node = process_kernel;
    process_exec_info->stream_id = AnfAlgo::GetStreamId(process_kernel);
    process_exec_info->execution_order_index = i;
    auto process_io_exec_info = std::make_shared<NodeIoExecInfo>();
    MS_EXCEPTION_IF_NULL(process_io_exec_info);
    process_io_exec_info->node_exec_info = process_exec_info;
    process_io_exec_info->inputs = {};
    process_io_exec_info->outputs = {};
    (*kernel_io_exec_info_map)[process_kernel] = process_io_exec_info;
  }

  for (auto &process_kernel : exec_kernels) {
    MS_EXCEPTION_IF_NULL(process_kernel);
    auto process_iter = kernel_io_exec_info_map->find(process_kernel);
    if (process_iter == kernel_io_exec_info_map->end()) {
      MS_LOG(INFO) << "Can't get kernel io execution info for  " << process_kernel->fullname_with_scope();
      continue;
    }
    auto process_io_exec_info = process_iter->second;
    MS_EXCEPTION_IF_NULL(process_io_exec_info);
    auto process_exec_info = process_iter->second->node_exec_info;
    MS_EXCEPTION_IF_NULL(process_exec_info);
    auto inputs = process_kernel->inputs();
    for (size_t i = 1; i < inputs.size(); i++) {
      auto input_node = common::AnfAlgo::VisitKernelWithReturnType(inputs[i], 0).first;
      MS_EXCEPTION_IF_NULL(input_node);
      if (AnfUtils::IsRealCNodeKernel(input_node)) {
        auto input_kernel = input_node->cast<CNodePtr>();
        MS_EXCEPTION_IF_NULL(input_kernel);
        auto iter = kernel_io_exec_info_map->find(input_kernel);
        if (iter == kernel_io_exec_info_map->end()) {
          MS_LOG(INFO) << "Can't get kernel io execution info for " << process_kernel->fullname_with_scope()
                       << "'s input node " << input_kernel->fullname_with_scope();
          continue;
        }
        auto input_io_exec_info = iter->second;
        auto input_exec_info = iter->second->node_exec_info;
        MS_EXCEPTION_IF_NULL(input_io_exec_info);
        process_io_exec_info->inputs.push_back(input_exec_info);
        input_io_exec_info->outputs.push_back(process_exec_info);
      }
    }
  }
}

void AclStreamAssign::AddBoundarySendRecvKernel(const NotNull<KernelGraphPtr> &kernel_graph, uint32_t record_stream_id,
                                                uint32_t wait_stream_id, std::vector<CNodePtr> *exec_order,
                                                std::map<size_t, std::set<size_t>> *no_event_streams,
                                                CNodePtr pre_cnode, CNodePtr next_cnode) {
  MS_LOG(INFO) << "Add boundary send recv kernel for stream " << record_stream_id << " to " << wait_stream_id
               << ", prev node : " << (pre_cnode == nullptr ? "null" : pre_cnode->fullname_with_scope())
               << ", next node : " << (next_cnode == nullptr ? "null" : next_cnode->fullname_with_scope());
  auto &resource_manager = AscendStreamMng::GetInstance();
  uint32_t event_id = resource_manager.ApplyNewEvent();
  auto event = resource_manager.ApplyRtEvent();
  auto event_generate_id = ++event_generate_id_;
  auto send_node = CreateSendApplyKernel(kernel_graph, event_id, record_stream_id, event_generate_id);
  common::AnfAlgo::SetNodeAttr(kAttrRecordEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), send_node);
  auto recv_node = CreateRecvApplyKernel(kernel_graph, event_id, record_stream_id, wait_stream_id, event_generate_id);
  common::AnfAlgo::SetNodeAttr(kAttrWaitEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), recv_node);
  exec_order->push_back(send_node);
  exec_order->push_back(recv_node);
  (*no_event_streams)[wait_stream_id].erase(record_stream_id);
  SetForSwitchInline(kernel_graph, send_node, recv_node, pre_cnode, next_cnode);
}

void AclStreamAssign::AddDelayedSendRecvKernel(const NotNull<mindspore::KernelGraphPtr> &kernel_graph,
                                               const CNodePtr &kernel, size_t exec_idx, uint32_t record_stream_id,
                                               const std::vector<CNodePtr> &origin_exec_order,
                                               std::vector<CNodePtr> *exec_order,
                                               mindspore::HashMap<size_t, std::vector<CNodePtr>> *delayed_recv_nodes) {
  constexpr int64_t kDefaultDelayNum = 1;
  constexpr int64_t kDefaultDelayFactor = 3;
  if (IsPrimitiveCNode(kernel, prim::kPrimMoveTo) && common::AnfAlgo::GetMoveToDstStr(kernel) == kToCpu) {
    // Get pre_fetch size.
    int64_t pre_fetch = kDefaultDelayNum;
    const auto &prim = GetCNodePrimitive(kernel);
    MS_EXCEPTION_IF_NULL(prim);
    const auto &attrs = prim->attrs();
    const auto &attr_iter = attrs.find(kAttrBackwardPrefetch);
    if (attr_iter != attrs.end()) {
      const auto &pre_fetch_value = attr_iter->second;
      if (pre_fetch_value->isa<Int64Imm>()) {
        pre_fetch = GetValue<int64_t>(pre_fetch_value) * kDefaultDelayFactor;
      }
    }
    // Create send and recv kernels.
    auto &resource_manager = AscendStreamMng::GetInstance();
    uint32_t event_id = resource_manager.ApplyNewEvent();
    auto event = resource_manager.ApplyRtEvent();
    auto event_generate_id = ++event_generate_id_;
    auto send_node = CreateSendApplyKernel(kernel_graph, event_id, record_stream_id, event_generate_id);
    common::AnfAlgo::SetNodeAttr(kAttrRecordEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), send_node);
    auto recv_node =
      CreateRecvApplyKernel(kernel_graph, event_id, record_stream_id, kDefaultStreamIndex, event_generate_id);
    common::AnfAlgo::SetNodeAttr(kAttrWaitEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), recv_node);
    exec_order->push_back(send_node);

    const auto max_exec_idx = origin_exec_order.size();
    auto node_before_recv_index = exec_idx + pre_fetch >= max_exec_idx ? max_exec_idx - 1 : exec_idx + pre_fetch;
    while (node_before_recv_index < max_exec_idx - 1) {
      const auto &node_before_recv = origin_exec_order[node_before_recv_index];
      if (AnfAlgo::GetStreamId(node_before_recv) == kDefaultStreamIndex) {
        break;
      }
      node_before_recv_index += 1;
    }
    (*delayed_recv_nodes)[node_before_recv_index].emplace_back(recv_node);
    MS_LOG(DEBUG) << "Add send and recv for MoveTo, send: " << exec_idx << ", recv: " << node_before_recv_index;
  }
  const auto &iter = delayed_recv_nodes->find(exec_idx);
  if (iter != delayed_recv_nodes->end()) {
    const auto &recv_nodes = iter->second;
    std::copy(recv_nodes.begin(), recv_nodes.end(), std::back_inserter(*exec_order));
  }
}

void AclStreamAssign::ProcessSideEffect(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr kernel,
                                        size_t process_stream_id, const CNodePtr last_kernel,
                                        std::vector<AnfNodePtr> *real_inputs,
                                        std::map<AnfNodePtr, std::set<size_t>> *side_effect_map,
                                        std::map<size_t, std::set<size_t>> *no_event_streams,
                                        std::vector<CNodePtr> *new_exec_orders) {
  bool has_side_effect = false;
  auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
  for (size_t i = 0; i < input_tensor_num; i++) {
    auto input_node = kernel->input(i + 1);
    MS_EXCEPTION_IF_NULL(input_node);
    if (HasAbstractMonad(input_node)) {
      has_side_effect = true;
      continue;
    }
    auto kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
    auto real_input = kernel_with_index.first;
    real_inputs->push_back(real_input);
  }
  auto prim = GetValueNode<PrimitivePtr>(kernel->input(0));
  if (prim != nullptr &&
      (GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_MEM) || GetPrimitiveFlag(prim, GRAPH_FLAG_SIDE_EFFECT_IO))) {
    has_side_effect = true;
  }

  if (has_side_effect) {
    for (auto real_input : (*real_inputs)) {
      auto &stream_set = (*side_effect_map)[real_input];
      for (auto stream_id : stream_set) {
        if (stream_id == process_stream_id) {
          continue;
        }
        auto &no_event_stream_set = (*no_event_streams)[process_stream_id];
        auto no_event_iter = no_event_stream_set.find(stream_id);
        if (no_event_iter == no_event_stream_set.end()) {
          continue;
        }
        MS_LOG(INFO) << "Add side effect event " << stream_id << " to " << process_stream_id << " for kernel "
                     << kernel->fullname_with_scope();
        AddBoundarySendRecvKernel(kernel_graph, stream_id, process_stream_id, new_exec_orders, no_event_streams,
                                  last_kernel, kernel);
      }
    }
  }
}

namespace {
std::string GeneratePath(size_t rank_id, const std::string &file_name, const std::string &suffix) {
  auto path = "./rank_" + std::to_string(rank_id) + "/";

  if (!file_name.empty()) {
    path += file_name;
  }
  if (!suffix.empty()) {
    path += "." + suffix;
  }

  auto file_path_opt = Common::CreatePrefixPath(path);
  if (!file_path_opt.has_value()) {
    MS_LOG(WARNING) << "Generate path for rank id : " << rank_id << ", file_name : " << file_name
                    << ", suffix : " << suffix << "failed.";
    return "";
  }
  ChangeFileMode(path, S_IWUSR | S_IRUSR);
  return path;
}

inline bool IsRecordNode(const CNodePtr &node) { return IsPrimitiveCNode(node, prim::kPrimStreamSend); }

inline bool IsWaitNode(const CNodePtr &node) { return IsPrimitiveCNode(node, prim::kPrimStreamRecv); }

inline bool IsStreamNode(const CNodePtr &node) { return IsRecordNode(node) || IsWaitNode(node); }

void DumpExecutionOrder(const std::string &file_name, const std::vector<CNodePtr> &exec_order) {
  auto ms_context = MsContext::GetInstance();
  auto rank_id = ms_context->get_param<int>(MS_CTX_DEVICE_ID);

  std::stringstream ss;
  ss << "node size : " << exec_order.size() << "\n";
  for (auto node : exec_order) {
    ss << node->fullname_with_scope() << ", stream id : " << AnfAlgo::GetStreamId(node);
    if (IsStreamNode(node)) {
      auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
      auto generate_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrRecordWaitEventStreamPairId);
      ss << ", event_id : " << event_id << ", generate_id : " << generate_id;
    }
    ss << "\n";
  }

  auto file_path = GeneratePath(rank_id, file_name, "txt");
  std::ofstream file_stream(file_path);
  file_stream << ss.str();
  file_stream.close();
}

struct EventStreamInfo {
  EventStreamInfo(aclrtEvent event, uint32_t stream_id, uint32_t event_id, uint32_t generate_id)
      : event_(event), stream_id_(stream_id), event_id_(event_id), generate_id_(generate_id) {}

  EventStreamInfo(CNodePtr node) {
    event_ = reinterpret_cast<aclrtEvent>(common::AnfAlgo::GetNodeAttr<uintptr_t>(node, kAttrRecordEvent));
    stream_id_ = AnfAlgo::GetStreamId(node);
    event_id_ = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
    generate_id_ = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrRecordWaitEventStreamPairId);
  }
  EventStreamInfo() = default;

  EventStreamInfo(const EventStreamInfo &) = default;
  EventStreamInfo(EventStreamInfo &&) = default;
  ~EventStreamInfo() = default;

  EventStreamInfo &operator=(const EventStreamInfo &) = default;
  EventStreamInfo &operator=(EventStreamInfo &&) = default;

  std::string ToString() {
    std::stringstream ss;
    ss << "event : " << event_ << ", stream_id : " << stream_id_ << ", event_id : " << event_id_
       << ", generate_id : " << generate_id_;
    return ss.str();
  }

  aclrtEvent event_;
  uint32_t stream_id_;
  uint32_t event_id_;
  uint32_t generate_id_;
};

struct StreamNodeOptimizer {
  StreamNodeOptimizer(const std::string &name) : name_(name) {}
  const std::string name_;
  std::vector<CNodePtr> operator()(const std::vector<CNodePtr> &exec_order) {
    DumpExecutionOrder(name_ + "_before_optimized", exec_order);

    std::vector<CNodePtr> ans;
    std::map<aclrtEvent, EventStreamInfo> merged_events;
    for (size_t i = 0, end = exec_order.size(); i < end;) {
      if (!IsStreamNode(exec_order[i])) {
        (void)ans.push_back(exec_order[i++]);
        continue;
      }
      // locate range info
      size_t range_start = i;
      size_t range_end = i;
      while (range_end < end && IsStreamNode(exec_order[range_end])) {
        range_end++;
      }
      i = range_end;
      MS_LOG(INFO) << "\tRange[" << range_start << "-" << range_end << "]";
      // extract stream id record/wait events
      const auto &[stream_id_record_nodes, stream_ids_wait_nodes] = PrepareRange(exec_order, range_start, range_end);
      // merge record events
      for (auto &[stream_id, record_nodes] : stream_id_record_nodes) {
        auto merge_record_node = *record_nodes.begin();
        auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(merge_record_node, kAttrEventId);
        MS_LOG(INFO) << "\tMerge record events for stream id : " << stream_id
                     << ", merged record node : " << merge_record_node->fullname_with_scope()
                     << ", event id : " << event_id;
        ans.emplace_back(merge_record_node);
        for (auto &record_node : record_nodes) {
          auto record_event =
            reinterpret_cast<aclrtEvent>(common::AnfAlgo::GetNodeAttr<uintptr_t>(record_node, kAttrRecordEvent));
          merged_events.emplace(record_event, EventStreamInfo(merge_record_node));
          MS_LOG(INFO) << "\t\t merge record node : " << record_node->fullname_with_scope() << " - "
                       << merged_events[record_event].ToString();
        }
      }
      // merge wait events
      for (auto &[stream_ids, wait_nodes] : stream_ids_wait_nodes) {
        MS_LOG(INFO) << "\tMerge wait events for stream : " << (uint32_t)stream_ids << "-"
                     << (uint32_t)(stream_ids >> 32);
        // Get max wait node
        uint32_t max_event_id = 0;
        CNodePtr max_wait_node = nullptr;
        for (auto &wait_node : wait_nodes) {
          auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(wait_node, kAttrEventId);
          if (event_id >= max_event_id) {
            max_event_id = event_id;
            max_wait_node = wait_node;
          }
        }
        auto wait_event =
          reinterpret_cast<aclrtEvent>(common::AnfAlgo::GetNodeAttr<uintptr_t>(max_wait_node, kAttrWaitEvent));
        auto [event, stream_id, event_id, generate_id] = merged_events[wait_event];
        if (wait_event != event) {
          MS_LOG(ERROR) << "wait event is not equal to event, wait event : " << wait_event << ", event : " << event;
        } else {
          MS_LOG(INFO) << "\t\tAdd wait node : " << max_wait_node->fullname_with_scope()
                       << " - stream id : " << stream_id << ", event id : " << event_id
                       << ", generate id : " << generate_id;
        }
        common::AnfAlgo::SetNodeAttr(kAttrRecordEvent, MakeValue(reinterpret_cast<uintptr_t>(wait_event)),
                                     max_wait_node);
        common::AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue(event_id), max_wait_node);
        common::AnfAlgo::SetNodeAttr(kAttrRecordWaitEventStreamPairId, MakeValue(generate_id), max_wait_node);
        ans.emplace_back(max_wait_node);
      }
    }

    ans = RemoveUnpairedNodes(ans);
    // clear resource, todo
    for (const auto [origin, event_stream_info] : merged_events) {
      if (origin == event_stream_info.event_) {
        MS_LOG(ERROR) << "SF - skip event " << origin;
        continue;
      }
      MS_LOG(ERROR) << "SF - destroy event " << origin;
    }

    DumpExecutionOrder(name_ + "_after_optimized", ans);
    return ans;
  }

  std::pair<std::map<uint32_t, std::set<CNodePtr>>, std::map<int64_t, std::set<CNodePtr>>> PrepareRange(
    const std::vector<CNodePtr> &exec_order, size_t start, size_t end) {
    std::map<uint32_t, std::set<CNodePtr>> stream_id_record_nodes;
    std::map<int64_t, std::set<CNodePtr>> stream_ids_wait_nodes;
    for (size_t i = start; i < end; i++) {
      auto node = exec_order[i];
      auto stream_id = AnfAlgo::GetStreamId(node);
      MS_LOG(INFO) << "\t\tPreprocess node : " << node->fullname_with_scope() << ", stream id : " << stream_id;
      if (IsRecordNode(node)) {
        stream_id_record_nodes[stream_id].insert(node);
      } else {
        auto record_stream_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrRecordEventStream);
        int64_t stream_ids = (int64_t)record_stream_id | (int64_t)stream_id << 32;
        stream_ids_wait_nodes[stream_ids].insert(node);
      }
    }
    return {stream_id_record_nodes, stream_ids_wait_nodes};
  }

  std::vector<CNodePtr> RemoveUnpairedNodes(std::vector<CNodePtr> exec_order) {
    // remove unpaired records. 0 -> 1-2,1-3
    std::map<uint32_t, size_t> paired_records;
    for (auto node : exec_order) {
      if (IsRecordNode(node)) {
        auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
        MS_LOG(INFO) << "event id " << event_id << " for record node : " << node->fullname_with_scope();
        auto pair_info = paired_records[event_id];
        pair_info |= 1;
        paired_records[event_id] = pair_info;
      } else if (IsWaitNode(node)) {
        auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
        MS_LOG(INFO) << "event id " << event_id << " for wait node : " << node->fullname_with_scope();
        auto pair_info = paired_records[event_id];
        pair_info |= 2;
        paired_records[event_id] = pair_info;
      }
    }

    size_t unpaired_record_count = 0;
    std::vector<CNodePtr> remove_unpaired_ans;
    remove_unpaired_ans.reserve(exec_order.size());
    for (auto node : exec_order) {
      if (IsStreamNode(node)) {
        auto event_id = common::AnfAlgo::GetNodeAttr<uint32_t>(node, kAttrEventId);
        auto pair_info = paired_records[event_id];
        if (pair_info != 3) {
          unpaired_record_count++;
          MS_LOG(INFO) << "remove node : " << node->fullname_with_scope() << ", event id : " << event_id;
          continue;
        }
      }
      remove_unpaired_ans.emplace_back(node);
    }
    MS_LOG(INFO) << "Unpaired record count : " << unpaired_record_count;
    return remove_unpaired_ans;
  }
};
}  // namespace

void AclStreamAssign::UpdateEventsToExecutionOrder(
  const NotNull<KernelGraphPtr> &kernel_graph,
  const mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> &send_after_node,
  const mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> &recv_before_node,
  const mindspore::HashMap<AnfNodePtr, std::set<size_t>> &producer_streams) {
  MS_LOG(DEBUG) << "Start UpdateEventsToExecutionOrder...";
  std::map<AnfNodePtr, std::set<size_t>> side_effect_map;
  std::map<size_t, std::set<size_t>> no_event_streams;  // wait_stream -> record_stream
  auto exec_kernels = kernel_graph->execution_order();
  mindspore::HashMap<size_t, std::vector<CNodePtr>> delayed_recv_nodes;
  std::vector<CNodePtr> new_exec_orders;

  std::set<size_t> streams_set;
  for (auto &kernel : exec_kernels) {
    auto process_stream_id = AnfAlgo::GetStreamId(kernel);
    if (process_stream_id != kDefaultStreamIndex) {
      streams_set.insert(process_stream_id);
    }
    no_event_streams[process_stream_id] = {};
  }
  for (const auto &stream : streams_set) {
    AddBoundarySendRecvKernel(kernel_graph, kDefaultStreamIndex, stream, &new_exec_orders, &no_event_streams);
  }
  CNodePtr last_kernel = nullptr;
  size_t cur_idx = 0;
  for (auto &kernel : exec_kernels) {
    auto before_iter = recv_before_node.find(kernel);
    if (before_iter != recv_before_node.end()) {
      (void)std::copy(before_iter->second.begin(), before_iter->second.end(), std::back_inserter(new_exec_orders));
    }
    auto process_stream_id = AnfAlgo::GetStreamId(kernel);
    if (process_stream_id != kDefaultStreamIndex) {
      static bool remove_boundary_send_recv_kernel = common::GetEnv("MS_REMOVE_EVENT") == "1";
      if (!remove_boundary_send_recv_kernel) {
        AddBoundarySendRecvKernel(kernel_graph, kDefaultStreamIndex, process_stream_id, &new_exec_orders,
                                  &no_event_streams, last_kernel, kernel);
      } else {
        MS_LOG(WARNING) << "Skip boundary send recv kernel main stream";
      }
      auto it = producer_streams.find(kernel);
      if (it != producer_streams.end()) {
        for (auto record_stream_id : it->second) {
          AddBoundarySendRecvKernel(kernel_graph, record_stream_id, process_stream_id, &new_exec_orders,
                                    &no_event_streams);
        }
      }
    }
    if (kernel_graph->enable_multi_stream() && IsPrimitiveCNode(kernel, std::make_shared<Primitive>(kSendOpName))) {
      AddBoundarySendRecvKernel(kernel_graph, process_stream_id, kDefaultStreamIndex, &new_exec_orders,
                                &no_event_streams, last_kernel, kernel);
    }
    std::vector<AnfNodePtr> real_inputs;
    ProcessSideEffect(kernel_graph, kernel, process_stream_id, last_kernel, &real_inputs, &side_effect_map,
                      &no_event_streams, &new_exec_orders);

    for (auto real_input : real_inputs) {
      side_effect_map[real_input].insert(process_stream_id);
    }
    for (auto &kv : no_event_streams) {
      if (kv.first != process_stream_id) {
        kv.second.insert(process_stream_id);
      }
    }
    new_exec_orders.push_back(kernel);
    AddDelayedSendRecvKernel(kernel_graph, kernel, cur_idx, process_stream_id, exec_kernels, &new_exec_orders,
                             &delayed_recv_nodes);
    last_kernel = kernel;
    auto after_iter = send_after_node.find(kernel);
    if (after_iter != send_after_node.end()) {
      (void)std::copy(after_iter->second.begin(), after_iter->second.end(), std::back_inserter(new_exec_orders));
    }
    cur_idx += 1;
  }
  auto graph_output = kernel_graph->output();
  auto graph_output_iter = recv_before_node.find(graph_output);
  if (graph_output_iter != recv_before_node.end()) {
    (void)std::copy(graph_output_iter->second.begin(), graph_output_iter->second.end(),
                    std::back_inserter(new_exec_orders));
  }
  for (const auto &stream : streams_set) {
    AddBoundarySendRecvKernel(kernel_graph, stream, kDefaultStreamIndex, &new_exec_orders, &no_event_streams);
  }
  static bool optimize_exec_order = common::GetEnv("MS_OPTIMIZE_EXEC_ORDER") == "1";
  if (optimize_exec_order) {
    // Optimize exec order
    StreamNodeOptimizer stream_node_optimizer(kernel_graph->ToString());
    const auto &optimized_exec_order = stream_node_optimizer(new_exec_orders);
    kernel_graph->set_execution_order(optimized_exec_order);
  } else {
    MS_LOG(WARNING) << "Skip optimize exec order";
    kernel_graph->set_execution_order(new_exec_orders);
  }
  MS_LOG(DEBUG) << "Finish UpdateEventsToExecutionOrder.";
}

void AclStreamAssign::ProcessStreamForInputs(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &kernel,
                                             const NodeIoExecInfoPtr &io_exec_info,
                                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv,
                                             mindspore::HashMap<AnfNodePtr, std::set<size_t>> *producer_streams) {
  MS_EXCEPTION_IF_NULL(io_exec_info);
  auto process_stream_id = AnfAlgo::GetStreamId(kernel);
  auto input_exec_info_list = io_exec_info->inputs;
  mindspore::HashMap<uint32_t, NodeExecInfoPtr> stream_max_exec_node_map;

  for (auto &input : input_exec_info_list) {
    MS_EXCEPTION_IF_NULL(input);
    auto input_stream_id = input->stream_id;
    auto iter = stream_max_exec_node_map.find(input_stream_id);
    if (iter == stream_max_exec_node_map.end()) {
      stream_max_exec_node_map[input_stream_id] = input;
    } else {
      MS_EXCEPTION_IF_NULL(iter->second);
      if (input->execution_order_index > iter->second->execution_order_index) {
        iter->second = input;
      }
    }
  }

  for (auto input_exec : stream_max_exec_node_map) {
    MS_EXCEPTION_IF_NULL(input_exec.second);
    if (input_exec.second->stream_id == process_stream_id) {
      continue;
    }
    (*producer_streams)[kernel].insert(input_exec.second->stream_id);
    MS_LOG(INFO) << "InsertEventsForInputs kernel name: " << kernel->fullname_with_scope()
                 << ", stream id : " << input_exec.second->stream_id;
  }
}

void AclStreamAssign::InsertEventsForOutputs(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &kernel,
                                             const NodeIoExecInfoPtr &io_exec_info,
                                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv) {
  MS_EXCEPTION_IF_NULL(io_exec_info);
  auto process_stream_id = AnfAlgo::GetStreamId(kernel);
  MS_LOG(INFO) << "InsertEventsForOutputs kernel name: " << kernel->fullname_with_scope();
  auto output_exec_info_list = io_exec_info->outputs;
  mindspore::HashMap<uint32_t, NodeExecInfoPtr> stream_min_exec_node_map;
  for (auto &output : output_exec_info_list) {
    MS_EXCEPTION_IF_NULL(output);
    auto output_stream_id = output->stream_id;
    auto iter = stream_min_exec_node_map.find(output_stream_id);
    if (iter == stream_min_exec_node_map.end()) {
      stream_min_exec_node_map[output_stream_id] = output;
    } else {
      MS_EXCEPTION_IF_NULL(iter->second);
      if (output->execution_order_index < iter->second->execution_order_index) {
        iter->second = output;
      }
    }
  }

  for (auto output_exec : stream_min_exec_node_map) {
    MS_EXCEPTION_IF_NULL(output_exec.second);
    if (output_exec.second->stream_id == process_stream_id) {
      MS_LOG(INFO) << "skip process_stream_id " << process_stream_id
                   << " output stream id: " << output_exec.second->stream_id;
      continue;
    }
    InsertEvents(kernel_graph, kernel, kernel, kernel_send, kernel_recv, output_exec.second->node);
  }
}

CNodePtr AclStreamAssign::CreateSendApplyKernel(const NotNull<KernelGraphPtr> &graph_ptr, uint32_t event_id,
                                                uint32_t stream_id, uint32_t event_generate_id) {
  auto send_op = std::make_shared<Primitive>(kStreamSendOpName);
  MS_EXCEPTION_IF_NULL(send_op);
  auto send_apply = std::make_shared<ValueNode>(send_op);
  MS_EXCEPTION_IF_NULL(send_apply);
  auto send_node_ptr = graph_ptr->NewCNode({send_apply});
  MS_EXCEPTION_IF_NULL(send_node_ptr);
  common::AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue(event_id), send_node_ptr);
  common::AnfAlgo::SetNodeAttr(kAttrRecordWaitEventStreamPairId, MakeValue(event_generate_id), send_node_ptr);
  AnfAlgo::SetStreamId(stream_id, send_node_ptr.get());
  return send_node_ptr;
}

CNodePtr AclStreamAssign::CreateRecvApplyKernel(const NotNull<KernelGraphPtr> &graph_ptr, uint32_t event_id,
                                                uint32_t record_stream_id, uint32_t stream_id,
                                                uint32_t event_generate_id) {
  auto recv_op = std::make_shared<Primitive>(kStreamRecvOpName);
  MS_EXCEPTION_IF_NULL(recv_op);
  auto recv_apply = std::make_shared<ValueNode>(recv_op);
  MS_EXCEPTION_IF_NULL(recv_apply);
  auto recv_node_ptr = graph_ptr->NewCNode({recv_apply});
  MS_EXCEPTION_IF_NULL(recv_node_ptr);
  common::AnfAlgo::SetNodeAttr(kAttrEventId, MakeValue(event_id), recv_node_ptr);
  common::AnfAlgo::SetNodeAttr(kAttrRecordEventStream, MakeValue(record_stream_id), recv_node_ptr);
  common::AnfAlgo::SetNodeAttr(kAttrRecordWaitEventStreamPairId, MakeValue(event_generate_id), recv_node_ptr);
  AnfAlgo::SetStreamId(stream_id, recv_node_ptr.get());
  return recv_node_ptr;
}

void AclStreamAssign::InsertEvents(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &parallel_cnode,
                                   const AnfNodePtr &node_before_send,
                                   mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                                   mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv,
                                   const AnfNodePtr &node_after_recv) {
  MS_LOG(INFO) << "InsertEvents kernel name: " << parallel_cnode->fullname_with_scope()
               << ", next node : " << (node_after_recv == nullptr ? "null" : node_after_recv->fullname_with_scope());
  MS_EXCEPTION_IF_NULL(kernel_send);
  MS_EXCEPTION_IF_NULL(kernel_recv);
  AscendStreamMng &resource_manager = AscendStreamMng::GetInstance();
  uint32_t event_id = resource_manager.ApplyNewEvent();
  auto event = resource_manager.ApplyRtEvent();
  auto send_stream_id = AnfAlgo::GetStreamId(node_before_send);
  auto event_generate_id = ++event_generate_id_;
  auto send_cnode = CreateSendApplyKernel(kernel_graph, event_id, send_stream_id, event_generate_id);
  common::AnfAlgo::SetNodeAttr(kAttrRecordEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), send_cnode);
  auto send_iter = kernel_send->find(node_before_send);
  if (send_iter == kernel_send->end()) {
    (*kernel_send)[node_before_send] = {send_cnode};
  } else {
    send_iter->second.push_back(send_cnode);
  }

  CNodePtr recv_cnode = CreateRecvApplyKernel(kernel_graph, event_id, send_stream_id,
                                              AnfAlgo::GetStreamId(node_after_recv), event_generate_id);
  common::AnfAlgo::SetNodeAttr(kAttrWaitEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), recv_cnode);
  auto process_iter = kernel_recv->find(node_after_recv);
  if (process_iter == kernel_recv->end()) {
    (*kernel_recv)[node_after_recv] = {recv_cnode};
  } else {
    process_iter->second.push_back(recv_cnode);
  }
  SetForSwitchInline(kernel_graph, send_cnode, recv_cnode, node_before_send, node_after_recv);
}

void AclStreamAssign::GenEventsForParallelOp(const NotNull<KernelGraphPtr> &kernel_graph,
                                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv,
                                             mindspore::HashMap<AnfNodePtr, std::set<size_t>> *producer_streams) {
  MS_LOG(DEBUG) << "Start GenEventsForParallelOp...";
  auto exec_kernels = kernel_graph->execution_order();
  mindspore::HashMap<CNodePtr, NodeIoExecInfoPtr> kernel_io_exec_info_map;
  GenKernelIoExecInfoMap(kernel_graph, &kernel_io_exec_info_map);
  for (auto &process_kernel : exec_kernels) {
    if (AnfAlgo::IsKernelSelectBackoffOp(process_kernel)) {
      continue;
    }
    MS_EXCEPTION_IF_NULL(process_kernel);
    auto process_stream_id = AnfAlgo::GetStreamId(process_kernel);
    if (process_stream_id == kDefaultStreamIndex) {
      continue;
    }
    MS_LOG(DEBUG) << "Start GenEvents For ParallelOp " << process_kernel->fullname_with_scope();
    auto process_iter = kernel_io_exec_info_map.find(process_kernel);
    if (process_iter == kernel_io_exec_info_map.end()) {
      MS_LOG(INFO) << "Can't get node io execution info for  " << process_kernel->fullname_with_scope();
      continue;
    }
    auto process_io_exec_info = process_iter->second;
    ProcessStreamForInputs(kernel_graph, process_kernel, process_io_exec_info, kernel_send, kernel_recv,
                           producer_streams);
    InsertEventsForOutputs(kernel_graph, process_kernel, process_io_exec_info, kernel_send, kernel_recv);
  }
  MS_LOG(DEBUG) << "Finish GenEventsForParallelOp.";
}

std::pair<CNodePtr, CNodePtr> AclStreamAssign::CreateSendRecvEventsPair(const NotNull<KernelGraphPtr> &kernel_graph,
                                                                        size_t send_stream_id, size_t wait_stream_id) {
  AscendStreamMng &resource_manager = AscendStreamMng::GetInstance();
  uint32_t event_id = resource_manager.ApplyNewEvent();
  auto event = resource_manager.ApplyRtEvent();
  auto event_generate_id = ++event_generate_id_;

  auto send_cnode = CreateSendApplyKernel(kernel_graph, event_id, send_stream_id, event_generate_id);
  common::AnfAlgo::SetNodeAttr(kAttrRecordEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), send_cnode);

  auto recv_cnode = CreateRecvApplyKernel(kernel_graph, event_id, send_stream_id, wait_stream_id, event_generate_id);
  common::AnfAlgo::SetNodeAttr(kAttrWaitEvent, MakeValue(reinterpret_cast<uintptr_t>(event)), recv_cnode);

  return std::make_pair(send_cnode, recv_cnode);
}

void AclStreamAssign::UpdateGPTOEventsToExecutionOrder(
  const NotNull<KernelGraphPtr> &kernel_graph,
  const std::vector<std::pair<CNodePtr, std::tuple<char, size_t, size_t, size_t>>> &mock_exec_order) {
  std::vector<CNodePtr> new_exec_order;
  auto exec_order_list = kernel_graph->execution_order();

  // Find all streams to protect between graphs
  std::set<size_t> streams_set;
  for (auto &kernel : exec_order_list) {
    auto process_stream_id = AnfAlgo::GetStreamId(kernel);
    if (process_stream_id != kDefaultStreamIndex) {
      streams_set.insert(process_stream_id);
    }
  }

  // Add stream events at the beginning of the graph
  for (const auto &stream : streams_set) {
    std::pair<CNodePtr, CNodePtr> send_recv_nodes = CreateSendRecvEventsPair(kernel_graph, kDefaultStreamIndex, stream);
    new_exec_order.push_back(send_recv_nodes.first);
    new_exec_order.push_back(send_recv_nodes.second);
  }

  // Materialize mock execution order
  std::map<size_t, CNodePtr> recv_event;
  for (auto pair : mock_exec_order) {
    const auto &cnode_ptr = pair.first;
    const auto &send_rcv = pair.second;

    if (cnode_ptr != nullptr) {
      if (common::AnfAlgo::GetCNodeName(cnode_ptr) == kSendOpName) {
        std::pair<CNodePtr, CNodePtr> events_pair =
          CreateSendRecvEventsPair(kernel_graph, AnfAlgo::GetStreamId(cnode_ptr), kDefaultStreamIndex);
        new_exec_order.push_back(events_pair.first);
        new_exec_order.push_back(events_pair.second);
      }
      new_exec_order.push_back(cnode_ptr);
      continue;
    }

    // Case of send/recv event
    const auto &event_type = std::get<0>(send_rcv);
    const auto &send_stream_id = std::get<1>(send_rcv);
    const auto &recv_stream_id = std::get<2>(send_rcv);
    const auto &event_id = std::get<3>(send_rcv);

    if (event_type == 's') {  // send case
      std::pair<CNodePtr, CNodePtr> events_pair =
        CreateSendRecvEventsPair(kernel_graph, send_stream_id, recv_stream_id);
      new_exec_order.push_back(events_pair.first);
      recv_event[event_id] = events_pair.second;
    } else {  // recv case
      new_exec_order.push_back(recv_event[event_id]);
    }
  }

  // Add stream events at the end of the graph
  for (const auto &stream : streams_set) {
    std::pair<CNodePtr, CNodePtr> send_recv_nodes = CreateSendRecvEventsPair(kernel_graph, stream, kDefaultStreamIndex);
    new_exec_order.push_back(send_recv_nodes.first);
    new_exec_order.push_back(send_recv_nodes.second);
  }

  kernel_graph->set_execution_order(new_exec_order);
}

void AclStreamAssign::InsertEventForNonTaskSink(
  const NotNull<KernelGraphPtr> &kernel_graph,
  const std::vector<std::pair<CNodePtr, std::tuple<char, size_t, size_t, size_t>>> &mock_exec_order) {
  mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> kernel_send;
  mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> kernel_recv;
  mindspore::HashMap<AnfNodePtr, std::set<size_t>> producer_streams;
  AnfAlgo::SetStreamId(kDefaultStreamIndex, kernel_graph->output().get());

  if (mock_exec_order.empty()) {
    GenEventsForParallelOp(kernel_graph, &kernel_send, &kernel_recv, &producer_streams);
    UpdateEventsToExecutionOrder(kernel_graph, kernel_send, kernel_recv, producer_streams);
  } else {
    UpdateGPTOEventsToExecutionOrder(kernel_graph, mock_exec_order);
  }
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
