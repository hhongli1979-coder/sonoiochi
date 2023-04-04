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

#include "recompute.h"
#include <queue>
#include <ctime>
#include <iostream>
#include <fstream>
#include "include/common/utils/utils.h"
#include "mindspore/core/utils/ms_context.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ir/dtype/type.h"
#include "mindspore/core/ir/dtype.h"
#include "include/backend/optimizer/helper.h"
#include "include/common/utils/recompute_helper.h"
#include "mindspore/core/ir/anf.h"
#include "mindspore/core/ir/manager.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace auto_recompute {
bool RecomputeV2::Run(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_LOG(INFO) << "Start Auto-RecomputeV2 algorithm";
  // Extract simple graph from execution order
  InitBasicInfo(kernel_graph.get());
  CalMaxTholdMemory(kernel_graph.get());
  if (!RecomputeNeeded()) {
    return true;
  }
  DoRecompute();
  InsertCommonRecomputedNodes(kernel_graph);
  kernel_graph->SetExecOrderByDefault();
  MS_LOG(INFO) << "Finish Auto-RecomputeV2";
  return true;
}

bool RecomputeV2::RecomputeNeeded() {
  std::vector<size_t> tensor_lifetime;
  tensor_lifetime.resize(cnode_list_.size());
  for (auto &node : cnode_list_) {
    for (auto &tensor : node->output_tensors_) {
      for (size_t t = tensor->lifetime_.start_; t <= tensor->lifetime_.end_; ++t) {
        tensor_lifetime[t] += tensor->aligned_size_;
      }
    }
  }
  if (tensor_lifetime.size() == 0) {
    return false;
  }
  auto peak = *max_element(tensor_lifetime.begin(), tensor_lifetime.end());
  if (peak < memory_budget_) {
    MS_LOG(INFO) << "current graph memory peak " << peak << "is lower than memory budget " << memory_budget_
                 << ", no need recompute";
    return false;
  }
  return true;
}

void RecomputeV2::CalMaxTholdMemory(const session::KernelGraph *graph) {
  auto ms_context = MsContext::GetInstance();
  float scale = ms_context->get_param<float>(MS_CTX_MEMORY_SCALE);
  auto max_device_memory = ms_context->get_param<float>(MS_CTX_MAX_DEVICE_MEMORY);
  size_t size_from_context = FloatToSize(max_device_memory * kGBToByte);
  if (size_from_context == 0) {
    MS_LOG(EXCEPTION) << "Max device memory must be set by user.";
  }
  size_t static_size = 0;
  auto graph_inputs = graph->inputs();
  auto graph_valid_input = graph->valid_inputs();
  graph_inputs.insert(graph_inputs.end(), graph->child_graph_result().begin(), graph->child_graph_result().end());
  std::set<AnfNodePtr> param_nodes;
  for (size_t i = 0; i < graph_inputs.size(); ++i) {
    auto input_node = graph_inputs[i];
    MS_EXCEPTION_IF_NULL(input_node);
    if (i < graph_valid_input.size() && !graph_valid_input[i]) {
      continue;
    }
    if (common::AnfAlgo::CheckPrimitiveType(input_node, prim::kPrimMakeTuple)) {
      auto outs = common::AnfAlgo::GetAllOutput(input_node);
      for (auto &out : outs) {
        MS_EXCEPTION_IF_NULL(out);
        param_nodes.insert(out);
      }
    }
    param_nodes.insert(input_node);
  }
  for (auto &item : param_nodes) {
    MS_EXCEPTION_IF_NULL(item);
    auto output_size = AnfAlgo::GetOutputTensorNum(item);
    for (size_t index = 0; index < output_size; index++) {
      static_size += AnfAlgo::GetOutputTensorMemSize(item, index);
    }
  }
  MS_LOG(INFO) << "static_size is " << static_size;
  if (static_size >= size_from_context) {
    MS_LOG(EXCEPTION) << "Static device memory must be smaller than max device memory.";
  }
  memory_budget_ = scale * (size_from_context - static_size);
  if (memory_budget_ <= 0) {
    MS_LOG(EXCEPTION) << "dynamic device memory must be grater than 0.";
  }
  MS_LOG(INFO) << "memory_budget_ is " << memory_budget_;
}

void RecomputeV2::InitBasicInfo(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  InitARNode(graph);
  InitARTensor(graph);
  InitARInputTensor(graph);
  InitNodeDependency();
  for (auto &cnode : cnode_list_) cnode->UpdateMemory();
}

void RecomputeV2::InitARNode(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  size_t node_index = 0;
  // TODO: Consider subgraph multiple call case
  for (const auto &cnode : kernel_cnodes) {
    MS_EXCEPTION_IF_NULL(cnode);
    auto node = std::make_shared<ARNode>(cnode, node_index);
    MS_EXCEPTION_IF_NULL(node);
    if (IsBpropNode(cnode)) {
      node->cannot_recompute_ = true;
      node->bp_node_ = true;
    }
    cnode_list_.push_back(node);
    nodes_map_[cnode.get()].push_back(node);
    node_index++;
  }
}

std::vector<size_t> RecomputeV2::GetKernelInferOutputSizeList(const CNodePtr &kernel) {
  std::vector<size_t> output_sizes;
  auto output_num = AnfAlgo::GetOutputTensorNum(kernel);
  for (size_t output_index = 0; output_index < output_num; ++output_index) {
    output_sizes.push_back(AnfAlgo::GetOutputTensorMemSize(kernel, output_index));
  }
  return output_sizes;
}

void RecomputeV2::InitARTensor(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    auto nodes = nodes_map_[kernel.get()];
    auto node = nodes[0];
    MS_EXCEPTION_IF_NULL(node);
    auto output_sizes = GetKernelInferOutputSizeList(kernel);
    auto index = 0;
    for (const auto &size : output_sizes) {
      auto tensor = std::make_shared<ARTensor>(node->GetID(), size);
      MS_EXCEPTION_IF_NULL(tensor);
      tensor->lifetime_.start_ = node->GetID();
      tensor->lifetime_.end_ = (nodes.size() > 1) ? nodes.back()->GetID() : node->GetID();
      tensor->lifetime_.fw_end_ = tensor->lifetime_.end_;
      if (AnfAlgo::OutputAddrExist(kernel, IntToSize(index))) {
        tensor->aligned_size_ = 0;
      }
      std::for_each(nodes.begin(), nodes.end(), [tensor](auto &node) {
        MS_EXCEPTION_IF_NULL(node);
        node->output_tensors_.push_back(tensor);
      });
      index++;
    }
  }
}

void RecomputeV2::InitARInputTensor(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool is_all_nop_node = opt::IsAllNopNode(graph);
  auto kernel_cnodes = graph->execution_order();
  for (const auto &kernel : kernel_cnodes) {
    InitCommonNodeInputs(is_all_nop_node, kernel);
  }
}

void RecomputeV2::InitCommonNodeInputs(bool is_all_nop_node, const CNodePtr &kernel) {
  auto nodes = nodes_map_[kernel.get()];
  auto node = nodes[0];
  MS_EXCEPTION_IF_NULL(node);

  // Extract input tensor
  auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(kernel);
  size_t real_input_index = 0;
  bool is_grad = node->bp_node_;
  for (size_t i = 0; i < input_tensor_num; i++) {
    auto input_node = kernel->input(i + 1);
    MS_EXCEPTION_IF_NULL(input_node);
    // TODO: Check the real meaning
    session::KernelWithIndex prenode_index;
    if (is_all_nop_node) {
      prenode_index = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, false);
    } else {
      prenode_index = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, true);
    }
    if (common::AnfAlgo::CheckPrimitiveType(prenode_index.first, prim::kPrimMakeTuple)) {
      MS_LOG(EXCEPTION) << "Input node [" << input_node->DebugString() << "]'s input " << i << " is MakeTuple";
    }

    MS_EXCEPTION_IF_NULL(prenode_index.first);
    if (!AnfUtils::IsRealCNodeKernel(prenode_index.first)) {
      auto op_name = common::AnfAlgo::GetCNodeName(kernel);
      TypeId input_origin_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(kernel, i);
      if ((op_name == kDynamicRNNOpName || op_name == kDynamicGRUV2OpName) && input_origin_type == kMetaTypeNone) {
        continue;
      }
      real_input_index++;
      continue;
    }

    auto iter = nodes_map_.find(prenode_index.first.get());
    if (iter == nodes_map_.end()) {
      MS_LOG(EXCEPTION) << "Kernel[" << kernel->fullname_with_scope() << "]'s input " << i << " ["
                        << prenode_index.first->fullname_with_scope() << "] is not init.";
    }
    auto pre_ar_node = iter->second.at(0);
    if (prenode_index.second > pre_ar_node->output_tensors_.size()) {
      MS_LOG(EXCEPTION) << "Output index " << prenode_index.second << " exceed input node ["
                        << prenode_index.first->fullname_with_scope() << "]'s outputs size "
                        << pre_ar_node->output_tensors_.size();
    }
    auto input_ar_tensor = pre_ar_node->output_tensors_[prenode_index.second];
    MS_EXCEPTION_IF_NULL(input_ar_tensor);
    std::for_each(nodes.begin(), nodes.end(),
                  [input_ar_tensor](auto &node) { node->input_tensors_.push_back(input_ar_tensor); });
    real_input_index++;
    if (is_grad) {
      pre_ar_node->has_bp_output_ = true;
      input_ar_tensor->to_grad_ = true;
    } else {
      for (auto &repeat_node : nodes) {
        if (input_ar_tensor->lifetime_.fw_end_ < repeat_node->GetID()) {
          input_ar_tensor->lifetime_.fw_end_ = repeat_node->GetID();
        }
      }
    }
    for (auto &repeat_node : nodes) {
      input_ar_tensor->destination_nodes_.insert(repeat_node->GetID());
      if (input_ar_tensor->lifetime_.end_ < repeat_node->GetID()) {
        input_ar_tensor->lifetime_.end_ = repeat_node->GetID();
      }
    }
  }
}

void RecomputeV2::InitNodeDependency() {
  for (auto &node : cnode_list_) {
    // Insert input tensor source id
    for (const auto &input_tensor : node->input_tensors_) {
      node->input_node_id_.insert(input_tensor->GetSourceNodeId());
      node->input_node_id_with_tensor_size_[input_tensor->GetSourceNodeId()] = input_tensor->aligned_size_;
    }
    for (const auto &output_tensor : node->output_tensors_) {
      node->output_node_id_.insert(output_tensor->destination_nodes_.begin(), output_tensor->destination_nodes_.end());
      for (auto id : output_tensor->destination_nodes_)
        node->output_node_id_with_tensor_size_[id] = output_tensor->aligned_size_;
    }
  }
}

void RecomputeV2::MarkNotRecomputeNode() {
  for (auto &cnode : cnode_list_) {
    if (CanNotRecomputed(cnode->origin_cnode_) || cnode->input_node_id_.empty() || cnode->output_node_id_.empty())
      cnode->cannot_recompute_ = true;
  }
}

std::vector<std::vector<size_t>> RecomputeV2::GetRanges() {
  MS_LOG(INFO) << "GetRanges";
  std::vector<std::vector<size_t>> ranges;
  std::vector<size_t> range;
  // 标记所有正反向
  for (auto node : cnode_list_) {
    if (node->bp_node_) continue;
    auto res = std::any_of(node->input_node_id_.begin(), node->input_node_id_.end(),
                           [&](size_t in_id) { return cnode_list_[in_id]->bp_node_; });
    if (res) node->bp_node_ = true;
  }
  size_t boundary = 0;
  for (size_t i = 1; i < cnode_list_.size(); ++i) {
    if (cnode_list_[i]->bp_node_) {
      boundary = i - 1;
      break;
    }
  }
  range.push_back(0);
  range.push_back(boundary);
  range.push_back(cnode_list_.size() - 1);
  ranges.push_back(range);
  MS_LOG(INFO) << "GetRanges done";
  return ranges;
}

// 切分出一个符合预算的方案，子图尽可能大
bool RecomputeV2::SplitToProperSeg(std::set<size_t> &ckpt_set, std::set<size_t> &native_set) {
  MS_LOG(INFO) << "SplitToProperSeg";
  std::vector<std::set<size_t>> origin_graphs;
  std::pair<size_t, size_t> peak_info;
  size_t peak = 0;
  size_t index;
  std::set<size_t> min_cut;
  while (true) {
    size_t ckpt_size = 0;
    for (auto ckpt_id : ckpt_set) {
      ckpt_size += cnode_list_[ckpt_id]->output_for_grad_memory_;
    }
    if (ckpt_size >= memory_budget_) {
      return false;
    }
    ckpt_set.insert(min_cut.begin(), min_cut.end());
    for (auto id : min_cut) native_set.erase(id);
    GetAllSubGraph(origin_graphs, native_set);
    peak_info = CurrentPeak(ckpt_set, origin_graphs);
    peak = peak_info.first;
    if (peak <= memory_budget_) {
      return true;
    }
    index = peak_info.second;
    auto peak_graph = origin_graphs[index];
    FindMinCut(peak_graph, min_cut);
  }
  MS_LOG(INFO) << "SplitToProperSeg";
  return true;
}

// 当前子图的最小cut,也就是最小集合，使得该图均匀切分为二
void RecomputeV2::FindMinCut(std::set<size_t> &max_graph, std::set<size_t> &min_cut) {
  min_cut.clear();
  std::vector<std::pair<size_t, std::set<ARTensorPtr>>> life;
  size_t boundary = *max_graph.rbegin();
  life.resize(boundary + 1);
  size_t left = *max_graph.begin();
  size_t right = *max_graph.rbegin();
  for (size_t i = left; i <= right; ++i) {
    if (max_graph.find(i) == max_graph.end()) continue;
    for (auto t : cnode_list_[i]->output_tensors_) {
      size_t end = t->lifetime_.fw_end_;
      if (t->lifetime_.fw_end_ > boundary) {
        for (auto oid : t->destination_nodes_) {
          if (oid <= boundary && max_graph.find(oid) != max_graph.end() && oid >= end) end = oid;
        }
      }
      if (end > boundary) {
        end = boundary;
      }
      for (auto s = t->lifetime_.start_; s <= end; ++s) {
        life[s].first += t->aligned_size_;
        life[s].second.insert(t);
      }
    }
  }
  struct NodeInfo {
    size_t id;
    size_t cost;
    std::set<ARTensorPtr> set;
  };
  std::vector<NodeInfo> graph_node_info;
  for (size_t i = left; i <= right; ++i) {
    if (max_graph.find(i) != max_graph.end()) {
      NodeInfo tmp_info = {i, life[i].first, life[i].second};
      graph_node_info.push_back(tmp_info);
    }
  }
  // sort(graph_node_info.begin(), graph_node_info.end(), [&](auto &a, auto &b) { return a.cost < b.cost; });
  std::set<size_t> exmin;
  for (size_t i = 1; i < graph_node_info.size() - 1; ++i) {
    if (graph_node_info[i].cost <= graph_node_info[i + 1].cost &&
        graph_node_info[i].cost <= graph_node_info[i - 1].cost) {
      exmin.insert(i);
    }
  }
  size_t mid = graph_node_info.size() / 2;
  size_t l;
  size_t r;
  for (auto id : exmin) {
    if (id <= mid) l = id;
    if (id >= mid) {
      r = id;
      break;
    }
  }
  size_t tarid = l;
  if (graph_node_info[r].cost < graph_node_info[l].cost) {
    tarid = r;
  }

  for (auto t : graph_node_info[tarid].set) {
    min_cut.insert(t->GetSourceNodeId());
  }
  std::cout << "choose index " << graph_node_info[tarid].id;
}

void RecomputeV2::GetMaxSubGraph(std::set<size_t> &native_set, std::set<size_t> &max_recomputed_sub_graph,
                                 bool get_inputs, bool get_outputs) {
  std::queue<size_t> nodes_to_visit;
  for (const auto &id : max_recomputed_sub_graph) {
    nodes_to_visit.push(id);
  }
  max_recomputed_sub_graph.clear();
  while (!nodes_to_visit.empty()) {
    auto current_id = nodes_to_visit.front();
    nodes_to_visit.pop();
    max_recomputed_sub_graph.insert(current_id);
    if (IsPrimitiveCNode(cnode_list_[current_id]->origin_cnode_, prim::kPrimUpdateState)) {
      continue;
    }
    if (get_inputs) {
      for (const auto &input_id : cnode_list_[current_id]->input_node_id_) {
        if (max_recomputed_sub_graph.find(input_id) == max_recomputed_sub_graph.end() &&
            native_set.find(input_id) != native_set.end()) {
          nodes_to_visit.push(input_id);
        }
      }
    }
    if (get_outputs) {
      for (const auto &output_id : cnode_list_[current_id]->output_node_id_) {
        if (max_recomputed_sub_graph.find(output_id) == max_recomputed_sub_graph.end() &&
            native_set.find(output_id) != native_set.end()) {
          nodes_to_visit.push(output_id);
        }
      }
    }
  }
}

void RecomputeV2::GetAllSubGraph(std::vector<std::set<size_t>> &origin_graphs, std::set<size_t> &native_set) {
  origin_graphs.clear();
  std::set<size_t> candidate_recompute;
  for (auto id : native_set) {
    if (cnode_list_[id]->has_bp_output_) {
      candidate_recompute.insert(id);
    }
  }
  std::set<size_t> visited;
  for (auto id : candidate_recompute) {
    if (visited.find(id) != visited.end()) {
      continue;
    }
    std::set<size_t> max_recomputed_sub_graph = {id};
    GetMaxSubGraph(native_set, max_recomputed_sub_graph, true, true);
    visited.insert(max_recomputed_sub_graph.cbegin(), max_recomputed_sub_graph.cend());
    //    std::set<size_t> origin_recomputed_nodes;
    //    for (auto mid : max_recomputed_sub_graph) {
    //      for (auto outid : cnode_list_[mid]->output_node_id_) {
    //        if (!cnode_list_[outid]->bp_node_ ||
    //            IsPrimitiveCNode(cnode_list_[outid]->origin_cnode_, prim::kPrimTupleGetItem)) {
    //          continue;
    //        }
    //        origin_recomputed_nodes.insert(mid);
    //      }
    //    }
    //    GetMaxSubGraph(native_set, origin_recomputed_nodes, true, false);
    //    origin_graphs.push_back(origin_recomputed_nodes);
    origin_graphs.push_back(max_recomputed_sub_graph);
  }
}

size_t RecomputeV2::FindOptIndex(std::set<size_t> &ckpt_set, std::vector<std::set<size_t>> &origin_graphs,
                                 size_t graph_id) {
  auto graph = origin_graphs[graph_id];
  for (auto id : graph) {
    if (IsPrimitiveCNode(cnode_list_[id]->origin_cnode_, prim::kPrimMatMul)) {
      return id;
    }
  }
  for (auto id : graph) {
    if (IsPrimitiveCNode(cnode_list_[id]->origin_cnode_, prim::kPrimTransData)) {
      return id;
    }
  }
  size_t cost = 0;
  size_t res_id = 0;
  for (auto id : graph) {
    if (cnode_list_[id]->input_memory_ >= cnode_list_[id]->output_memory_) {
      if (cnode_list_[id]->input_memory_ - cnode_list_[id]->output_memory_ >= cost) {
        res_id = id;
      }
    }
  }
  return res_id;
}

// 每个重计算子图加上该图前边的ckpt节点的累计peak
std::pair<size_t, size_t> RecomputeV2::CurrentPeak(std::set<size_t> &ckpt_set,
                                                   std::vector<std::set<size_t>> &origin_graphs) {
  size_t tar_graph = 0;
  size_t tar_peak = 0;
  for (size_t i = 0; i < origin_graphs.size(); ++i) {
    auto graph = origin_graphs[i];
    // 图的输出
    size_t graph_grad_out = 0;
    for (auto id : graph) {
      graph_grad_out += cnode_list_[id]->output_for_grad_memory_;
    }
    // 每个子图对应的ckpt范围
    size_t ckpt_boundary = 0;
    for (auto id : graph) {
      for (auto in_id : cnode_list_[id]->input_node_id_) {
        if (ckpt_set.find(in_id) != ckpt_set.end() && in_id > ckpt_boundary) {
          ckpt_boundary = in_id;
        }
      }
    }
    size_t ckpt_memory = 0;
    for (auto id : ckpt_set) {
      if (id > ckpt_boundary) break;
      ckpt_memory += cnode_list_[id]->output_for_grad_memory_;
      for (auto tensor : cnode_list_[id]->output_tensors_) {
        if (tensor->to_grad_) continue;
        bool ret = std::any_of(tensor->destination_nodes_.begin(), tensor->destination_nodes_.end(),
                               [&](size_t dest_id) { return graph.find(dest_id) != graph.end(); });
        if (ret) {
          ckpt_memory += tensor->aligned_size_;
        }
      }
    }
    if (ckpt_memory + graph_grad_out > tar_peak) {
      tar_peak = ckpt_memory + graph_grad_out;
      tar_graph = i;
    }
  }
  std::pair<size_t, size_t> res = {tar_peak, tar_graph};
  return res;
}

bool RecomputeV2::SelectRecomputeNode(size_t start, size_t boundary, size_t end) {
  std::set<size_t> ckpt_set;    // ckpt的节点
  std::set<size_t> native_set;  // 待重计算节点
  for (size_t i = start; i <= boundary; ++i) {
    auto node = cnode_list_[i];
    if (node->cannot_recompute_) {
      ckpt_set.insert(node->GetID());
    } else {
      native_set.insert(node->GetID());
    }
  }

  //先切分出一个符合预算的方案，子图尽可能大
  if (!SplitToProperSeg(ckpt_set, native_set)) {
    return false;
  }

  while (true) {
    std::vector<std::set<size_t>> origin_graphs;
    GetAllSubGraph(origin_graphs, native_set);
    auto peak_info = CurrentPeak(ckpt_set, origin_graphs);
    if (peak_info.first > memory_budget_) {
      break;
    } else {
      auto index = FindOptIndex(ckpt_set, origin_graphs, peak_info.second);
      if (index == 0) {
        break;
      }
      ckpt_set.insert(index);
      native_set.erase(index);
    }
  }

  for (auto id : native_set) {
    auto &origin_cnode = cnode_list_[id]->origin_cnode_;
    origin_cnode->AddAttr(kAttrRecompute, MakeValue(true));
  }
  return true;
}

bool RecomputeV2::DoRecompute() {
  auto range_set = GetRanges();
  for (auto item : range_set) {
    if (!SelectRecomputeNode(item[0], item[1], item[2])) {
      return false;
    }
  }
  return true;
}
}  // namespace auto_recompute
}  // namespace mindspore