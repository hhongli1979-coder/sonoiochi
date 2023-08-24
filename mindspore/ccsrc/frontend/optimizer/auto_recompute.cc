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

#include "frontend/optimizer/auto_recompute.h"
#include <list>
#include <vector>
#include <queue>
#include "ir/func_graph.h"
#include "utils/anf_utils.h"
#include "utils/ms_context.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/recompute_helper.h"
#include "include/backend/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
bool SetPrimRecompute(CNodePtr &cnode) {
  auto prim = GetCNodePrimitive(cnode);
  if (prim == nullptr) {
    return false;
  }
  auto prim_recompute_attr = prim->GetAttr(kAttrRecompute);
  if (prim_recompute_attr != nullptr && prim_recompute_attr->isa<BoolImm>()) {
    auto prim_recompute_val = static_cast<int>(GetValue<bool>(prim_recompute_attr));
    return prim_recompute_val == 1;
  }
  return false;
}

bool IsControlNode(const CNodePtr &node) {
  static mindspore::HashSet<PrimitivePtr> control_op_list{prim::kPrimPartial,     prim::kPrimCall, prim::kPrimSwitch,
                                                          prim::kPrimSwitchLayer, prim::kPrimSend, prim::kPrimReceive};
  return std::any_of(control_op_list.begin(), control_op_list.end(),
                     [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
}
}  // namespace
constexpr size_t kNopNodeRealInputIndex = 1;

common::KernelWithIndex AutoRecompute::GetVisitKernelWithReturnType(const AnfNodePtr &ori_node, size_t ori_index) {
  auto prenode = common::AnfAlgo::VisitKernelWithReturnType(ori_node, ori_index, false, {prim::kPrimTupleGetItem});
  while (prenode.first->isa<CNode>() && nodes_map_.find(prenode.first.get()) == nodes_map_.end()) {
    auto cnode = prenode.first->cast<CNodePtr>();
    if (!common::AnfAlgo::IsNopNode(cnode)) {
      MS_LOG(EXCEPTION) << "Node[" << ori_node->fullname_with_scope() << "] find input node["
                        << cnode->fullname_with_scope() << "] doesn't exist in nodes_map and is not a nop node!!!!";
    }
    prenode = common::AnfAlgo::VisitKernelWithReturnType(cnode->input(kNopNodeRealInputIndex), 0, false);
  }
  return prenode;
}

void AutoRecompute::InitBasicInfo(const FuncGraphManagerPtr &mng, const std::vector<CNodePtr> &cnodes) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_LOG(WARNING) << "generate arnode";
  for (size_t i = 0; i < cnodes.size(); i++) {
    auto &node = cnodes[i];
    if (IsControlNode(node)) {
      MS_LOG(WARNING) << "control node, stop traverse.";
      break;
    }
    auto full_name = node->fullname_with_scope();
    auto arnode = std::make_shared<ARNode>(node, i, full_name);
    if (CanNotRecomputed(node) || IsBpropNode(node)) {
      arnode->fix_ = true;
    }
    if (IsBpropNode(node)) {
      arnode->grad_ = true;
      last_grad_ = i;
    }
    if (common::AnfAlgo::IsCommunicationOp(node)) {
      arnode->comm_ = true;
    }
    if (IsPrimitiveCNode(node, prim::kPrimAdd)) {
      auto node_users = mng->node_users();
      auto output_iter = node_users.find(node);
      if (output_iter != node_users.end()) {
        auto node_index_set = output_iter->second;
        for (const auto &node_index : node_index_set) {
          if (IsPrimitiveCNode(node_index.first, prim::kPrimDepend)) {
            auto depend = node_index.first->cast<CNodePtr>();
            if (IsPrimitiveCNode(depend->input(2), prim::kPrimUpdateState)) {
              arnode->fix_ = true;
              break;
            }
          }
        }
      }
    }
    node_list_.push_back(arnode);
    auto key = node.get();
    auto &nodes = nodes_map_[key];
    nodes.push_back(arnode);
    auto output_size = AnfUtils::GetOutputTensorNum(node);
    for (size_t j = 0; j < output_size; ++j) {
      auto type = common::AnfAlgo::GetOutputInferDataType(node, j);
      auto shape = common::AnfAlgo::GetOutputInferShape(node, j);
      size_t type_size = GetTypeByte(TypeIdToType(type));
      auto tensor_size = type_size * SizeOf(shape);
      auto artensor = std::make_shared<ARTensor>(i, tensor_size);
      artensor->lifetime_.first = nodes.front()->id_;
      artensor->lifetime_.second = nodes.back()->id_;
      arnode->output_tensors_.push_back(artensor);
    }
  }
  MS_LOG(WARNING) << "generate input tensor";
  for (size_t i = 0; i < cnodes.size(); i++) {
    auto &cnode = cnodes[i];
    if (IsControlNode(cnode)) {
      MS_LOG(WARNING) << "control node, stop traverse.";
      break;
    }
    auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(cnode);
    for (size_t i = 0; i < input_tensor_num; i++) {
      auto input_node = cnode->input(i + 1);
      MS_EXCEPTION_IF_NULL(input_node);
      auto prenode_index = GetVisitKernelWithReturnType(input_node, 0);
      if (IsPrimitiveCNode(cnode, prim::kPrimTupleGetItem)) {
        prenode_index.second = common::AnfAlgo::GetTupleGetItemOutIndex(cnode);
      }
      MS_EXCEPTION_IF_NULL(prenode_index.first);
      if (!AnfUtils::IsRealCNodeKernel(prenode_index.first)) {
        continue;
      }
      auto iter = nodes_map_.find(prenode_index.first.get());
      if (iter == nodes_map_.end()) {
        MS_LOG(EXCEPTION) << "Kernel[" << cnode->fullname_with_scope() << "]'s input " << i << " ["
                          << prenode_index.first->fullname_with_scope() << "] is not init.";
      }
      auto pre_node = iter->second.at(0);
      if (prenode_index.second > pre_node->output_tensors_.size()) {
        MS_LOG(EXCEPTION) << "Output index " << prenode_index.second << " exceed input node ["
                          << prenode_index.first->fullname_with_scope() << "]'s outputs size "
                          << pre_node->output_tensors_.size();
      }
      auto input_tensor = pre_node->output_tensors_[prenode_index.second];
      MS_EXCEPTION_IF_NULL(input_tensor);
      auto nodes = nodes_map_[cnode.get()];
      std::for_each(nodes.begin(), nodes.end(),
                    [input_tensor](auto &node) { node->input_tensors_.push_back(input_tensor); });
      for (auto &repeat_node : nodes) {
        input_tensor->destination_nodes_.insert(repeat_node->id_);
        if (input_tensor->lifetime_.second < repeat_node->id_) {
          input_tensor->lifetime_.second = repeat_node->id_;
        }
      }
    }
  }
  MS_LOG(WARNING) << "generate node dependency";
  InitNodeDependency();
}

void AutoRecompute::InitNodeDependency() {
  for (auto &node : node_list_) {
    // Insert input tensor source id
    for (const auto &input_tensor : node->input_tensors_) {
      node->input_node_id_.insert(input_tensor->source_node_id_);
      // node->input_node_id_with_tensor_size_[input_tensor->source_node_id_] = input_tensor->original_size_;
    }
    for (const auto &output_tensor : node->output_tensors_) {
      node->output_node_id_.insert(output_tensor->destination_nodes_.begin(), output_tensor->destination_nodes_.end());
      //      for (auto id : output_tensor->destination_nodes_)
      //        node->output_node_id_with_tensor_size_[id] = output_tensor->original_size_;
    }
  }
}

void AutoRecompute::GetAllSubGraphs(const std::set<size_t> &mark_set, std::vector<std::set<size_t>> &sub_graphs) {
  std::set<size_t> rest_set;
  rest_set.insert(mark_set.begin(), mark_set.end());
  while (!rest_set.empty()) {
    auto seed = *rest_set.begin();
    std::queue<size_t> to_visit;
    std::set<size_t> visited;
    to_visit.push(seed);
    visited.insert(seed);
    while (!to_visit.empty()) {
      auto cur_id = to_visit.front();
      to_visit.pop();
      std::set<size_t> inout_id;
      inout_id.insert(node_list_[cur_id]->input_node_id_.begin(), node_list_[cur_id]->input_node_id_.end());
      inout_id.insert(node_list_[cur_id]->output_node_id_.begin(), node_list_[cur_id]->output_node_id_.end());
      for (const auto &id : inout_id) {
        if (rest_set.find(id) != rest_set.end() && visited.find(id) == visited.end()) {
          to_visit.push(id);
          visited.insert(id);
        }
      }
    }
    for (auto id : visited) {
      rest_set.erase(id);
    }
    sub_graphs.push_back(visited);
  }
}

bool AutoRecompute::FindNextNode(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline,
                                 size_t &choose) {
  size_t max_size = 0;
  for (auto id : ckpt_set) {
    if (node_list_[id]->fix_) {
      continue;
    }
    size_t cur_size = 0;
    for (auto tensor : node_list_[id]->output_tensors_) {
      auto res = std::any_of(tensor->destination_nodes_.begin(), tensor->destination_nodes_.end(),
                             [mark_set, bdline](size_t output_id) {
                               return mark_set.find(output_id) != mark_set.end() || output_id > bdline;
                             });
      if (res) {
        cur_size += tensor->original_size_;
      }
    }
    if (cur_size > max_size) {
      max_size = cur_size;
      choose = id;
    }
  }
  return max_size != 0;
}

size_t AutoRecompute::GetCkptSize(const std::set<size_t> &ckpt_set) {
  size_t size = 0;
  for (auto id : ckpt_set) {
    for (auto t : node_list_[id]->output_tensors_) {
      bool add = std::any_of(t->destination_nodes_.begin(), t->destination_nodes_.end(),
                             [&](size_t tid) { return ckpt_set.find(tid) == ckpt_set.end(); });
      if (add) {
        size += t->original_size_;
      }
    }
  }
  return size;
}

void AutoRecompute::InitCkptSet(std::set<size_t> &ckpt_set) {
  std::vector<size_t> memory;
  memory.resize(node_list_.size());
  for (auto node : node_list_) {
    for (auto tensor : node->output_tensors_) {
      for (auto life = tensor->lifetime_.first; life <= tensor->lifetime_.second; ++life) {
        memory[life] += tensor->original_size_;
      }
    }
  }
  auto bdline = static_cast<size_t>(max_element(memory.begin(), memory.end()) - memory.begin());
  for (size_t i = 0; i < bdline; ++i) {
    ckpt_set.insert(i);
  }
}

void AutoRecompute::DoRecompute() {
  std::set<size_t> ckpt_set;
  std::set<size_t> mark_set;
  InitCkptSet(ckpt_set);
  MS_LOG(WARNING) << "ckpt_set size is " << ckpt_set.size();
  auto init_size = GetCkptSize(ckpt_set);
  MS_LOG(WARNING) << "init ckpt size is " << init_size;
  auto ratio = MsContext::GetInstance()->get_param<float>(MS_CTX_AUTO_RECOMPUTE_RATIO);
  if (ratio >= 1 || ratio <= 0) {
    MS_LOG(ERROR) << "recompute ratio must be in range (0, 1).";
    return;
  }
  size_t mark_upper = static_cast<size_t>(ratio * ckpt_set.size());
  size_t choose = 0;
  do {
    if (!FindNextNode(ckpt_set, mark_set, ckpt_set.size(), choose)) {
      MS_LOG(WARNING) << "no new mark node";
      break;
    }
    MS_LOG(WARNING) << "choose node " << choose;
    ckpt_set.erase(choose);
    mark_set.insert(choose);
    if (mark_set.size() >= mark_upper) {
      MS_LOG(WARNING) << "exceed upper";
      break;
    }
  } while (1);

  MS_LOG(WARNING) << "ckpt_set size " << ckpt_set.size() << " mark_set size " << mark_set.size();
  for (auto id : mark_set) {
    auto &origin_cnode = node_list_[id]->origin_cnode_;
    auto prim = GetCNodePrimitive(origin_cnode);
    MS_EXCEPTION_IF_NULL(prim);
    prim->AddAttr(kAttrRecompute, MakeValue(true));
  }
}

size_t AutoRecompute::GetCkptSize(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline) {
  size_t size = 0;
  for (auto id : ckpt_set) {
    for (auto t : node_list_[id]->output_tensors_) {
      bool add = std::any_of(t->destination_nodes_.begin(), t->destination_nodes_.end(),
                             [&](size_t tid) { return mark_set.find(tid) != mark_set.end() || tid > bdline; });
      if (add) {
        size += t->original_size_;
      }
    }
  }
  return size;
}

bool AutoRecompute::HandleCurrentPeak(std::set<size_t> &ckpt_set, std::set<size_t> &mark_set, size_t bdline) {
  do {
    size_t current_size = GetCkptSize(ckpt_set, mark_set, bdline);
    if (current_size < target_) {
      MS_LOG(ERROR) << "current peak lower than target, stop.";
      return true;
    }
    size_t choose = 0;
    if (!FindNextNode(ckpt_set, mark_set, bdline, choose)) {
      MS_LOG(ERROR) << "no new node can recompute, stop.";
      return false;
    }
    MS_LOG(ERROR) << "choose node " << choose;
    ckpt_set.erase(choose);
    mark_set.insert(choose);
  } while (1);
}

void AutoRecompute::GetPeakInfo(std::set<size_t> &mark_set, std::set<size_t> &ckpt_set,
                                std::pair<size_t, size_t> &peak) {
  std::vector<size_t> memory;
  memory.resize(node_list_.size());
  for (size_t i = 0; i < last_grad_; ++i) {
    if (mark_set.find(i) != mark_set.end() || node_list_[i]->grad_ || node_list_[i]->comm_) {
      continue;
    }
    auto node = node_list_[i];
    for (auto tensor : node->output_tensors_) {
      for (auto life = tensor->lifetime_.first; life <= tensor->lifetime_.second; ++life) {
        memory[life] += tensor->original_size_;
      }
    }
  }
  auto bdline = static_cast<size_t>(max_element(memory.begin(), memory.end()) - memory.begin());
  for (size_t i = 0; i < bdline; ++i) {
    if (mark_set.find(i) == mark_set.end()) {
      ckpt_set.insert(i);
    }
  }
  peak.first = bdline;
  peak.second = memory[bdline];
}

void AutoRecompute::DoRecompute1() {
  auto ratio = MsContext::GetInstance()->get_param<float>(MS_CTX_AUTO_RECOMPUTE_RATIO);
  if (ratio >= 1 || ratio <= 0) {
    MS_LOG(ERROR) << "recompute ratio must be in range (0, 1).";
    return;
  }
  size_t mem_upper = static_cast<size_t>((1 - ratio) * target_);
  MS_LOG(ERROR) << "ratio is " << ratio << " try to set memory upper " << mem_upper;
  target_ = mem_upper;
  std::set<size_t> mark_set;
  do {
    std::set<size_t> ckpt_set;
    std::pair<size_t, size_t> peak;
    GetPeakInfo(mark_set, ckpt_set, peak);
    MS_LOG(ERROR) << "peak index " << peak.first << " peak size " << peak.second;
    if (peak.second < target_) {
      MS_LOG(ERROR) << "The peak is lower than mem_upper, we can stop.";
      break;
    }
    MS_LOG(ERROR) << "enter loop **********************************************";
    if (!HandleCurrentPeak(ckpt_set, mark_set, peak.first)) {
      MS_LOG(ERROR) << "no new node can recompute, stop.";
      break;
    }
  } while (1);

  MS_LOG(ERROR) << "mark_set size " << mark_set.size();
  for (auto id : mark_set) {
    auto &origin_cnode = node_list_[id]->origin_cnode_;
    origin_cnode->AddAttr(kAttrRecompute, MakeValue(true));
  }
}

void AutoRecompute::CalStaticMemSize(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto parameters = graph->parameters();
  size_t total_size = 0;
  for (auto param : parameters) {
    auto type = common::AnfAlgo::GetOutputInferDataType(param, 0);
    size_t type_size = GetTypeByte(TypeIdToType(type));
    auto shape = common::AnfAlgo::GetOutputInferShape(param, 0);
    auto param_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
    total_size += param_size;
  }
  MS_LOG(ERROR) << "total static size " << total_size;
  auto memory_max_size = MsContext::GetInstance()->get_param<float>(MS_CTX_MAX_DEVICE_MEMORY);
  MS_LOG(ERROR) << "memory_max_size(GB): " << memory_max_size;
  size_t byte_var = memory_max_size * kGBToByte;
  if (total_size > byte_var) {
    MS_LOG(EXCEPTION) << "static size > memory_max_size " << byte_var;
  }
  target_ = byte_var - total_size;
}

void AutoRecompute::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  if (std::any_of(orders.begin(), orders.end(), [&](auto &node) { return SetPrimRecompute(node); })) {
    MS_LOG(ERROR) << "some node has been set recompute by user, the auto recompute will be skipped.";
    return;
  }
  if (!std::any_of(orders.begin(), orders.end(), [&](auto &node) { return IsBpropNode(node); })) {
    MS_LOG(WARNING) << "current graph is not a training graph, the auto recompute will be skipped.";
    return;
  }
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  std::vector<CNodePtr> topo_nodes(orders.cbegin(), orders.cend());
  CalStaticMemSize(graph);
  InitBasicInfo(mng, topo_nodes);
  DoRecompute1();
}
}  // namespace opt
}  // namespace mindspore