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
#include "include/common/utils/parallel_context.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/recompute_helper.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "frontend/parallel/step_parallel.h"
#include "mindspore/core/ops/framework_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/other_ops.h"
#include "mindspore/core/ops/nn_ops.h"
#include "mindspore/core/ops/array_ops.h"

namespace mindspore {
namespace opt {
namespace {
// bool HasPrimRecomputeAttr(CNodePtr &node) {
//   auto cnode = node->cast<CNodePtr>();
//   auto prim = GetCNodePrimitive(cnode);
//   if (prim == nullptr) {
//     return false;
//   }
//   auto prim_recompute_attr = prim->GetAttr(kAttrRecompute);
//   if (prim_recompute_attr != nullptr && prim_recompute_attr->isa<BoolImm>()) {
//     auto prim_recompute_val = static_cast<int>(GetValue<bool>(prim_recompute_attr));
//     return prim_recompute_val == 1;
//   }
//   return false;
// }

} // namespace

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

void AutoRecompute::InitNodeDependency() {
  for (auto &node : arnode_list_) {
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

void AutoRecompute::CalStaticMemSize(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  size_t device_size = static_cast<size_t> (
    MsContext::GetInstance()->get_param<float>(MS_CTX_MAX_DEVICE_MEMORY) * kGBToByte);
  MS_LOG(ERROR) << "device size: " << device_size;
  auto parameters = graph->parameters();
  size_t static_size = 0;
  for (auto param : parameters) {
    auto type = common::AnfAlgo::GetOutputInferDataType(param, 0);
    size_t type_size = GetTypeByte(TypeIdToType(type));
    auto shape = common::AnfAlgo::GetOutputInferShape(param, 0);
    size_t param_size = std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>());
    static_size += param_size;
  }
  MS_LOG(ERROR) << "static size: " << static_size;
  if(static_size > device_size) {
    MS_LOG(EXCEPTION) << "static size > device size";
  }
  dynamic_size_ = device_size - static_size;
}

void AutoRecompute::InitBasicInfo(const FuncGraphManagerPtr &mng, const std::vector<CNodePtr> &cnodes) {
  MS_EXCEPTION_IF_NULL(mng);
  for (size_t i = 0; i < cnodes.size(); i++) {
    const auto &cnode = cnodes[i];
    if (IsBpropNode(cnode)) {
      last_grad_ = i + 1;
    }
  }
  for (size_t i = 0; i < last_grad_; i++) {
    const auto &cnode = cnodes[i];
    auto fullname = cnode->fullname_with_scope();
    auto arnode = std::make_shared<ARNode>(cnode, i, fullname);
    if (IsBpropNode(cnode)) {
      arnode->grad_ = true;
      arnode->fix_ = true;
    }
    if (CanNotRecomputed(cnode)) {
      arnode->fix_ = true;
    }
    if (common::AnfAlgo::IsCommunicationOp(cnode)) {
      arnode->comm_ = true;
    }
    if(IsPrimitiveCNode(cnode, prim::kPrimLoad)) {
        arnode->ignore_ = true;
    }
    if (IsPrimitiveCNode(cnode, prim::kPrimAdd)) {
      auto node_users = mng->node_users();
      auto output_iter = node_users.find(cnode);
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
    arnode_list_.push_back(arnode);
    auto key = cnode.get();
    auto &nodes = nodes_map_[key];
    nodes.push_back(arnode);
    auto output_size = AnfUtils::GetOutputTensorNum(cnode);
    for (size_t j = 0; j < output_size; ++j) {
      auto type = common::AnfAlgo::GetOutputInferDataType(cnode, j);
      auto shape = common::AnfAlgo::GetOutputInferShape(cnode, j);
      size_t type_size = GetTypeByte(TypeIdToType(type));
      auto tensor_size = type_size * SizeOf(shape);
      auto artensor = std::make_shared<ARTensor>(i, tensor_size);
      artensor->lifetime_.first = nodes.front()->origin_id_;
      artensor->lifetime_.second = nodes.back()->origin_id_;
      arnode->output_tensors_.push_back(artensor);
    }
  }
  MS_LOG(ERROR) << "generate input tensor";
  for (size_t i = 0; i < last_grad_; i++) {
    auto &cnode = cnodes[i];
    auto input_tensor_num = common::AnfAlgo::GetInputTensorNum(cnode);
    for (size_t i = 0; i < input_tensor_num; i++) {
      auto input_node = cnode->input(i + 1);
      MS_EXCEPTION_IF_NULL(input_node);
      auto prenode_index = GetVisitKernelWithReturnType(input_node, 0);
      if (IsPrimitiveCNode(cnode, prim::kPrimTupleGetItem)) {
        prenode_index.second = common::AnfAlgo::GetTupleGetItemOutIndex(cnode);
      }
      MS_EXCEPTION_IF_NULL(prenode_index.first);
      if(!prenode_index.first->isa<CNode>()) {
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
        input_tensor->destination_nodes_.insert(repeat_node->origin_id_);
        if (input_tensor->lifetime_.second < repeat_node->origin_id_) {
          input_tensor->lifetime_.second = repeat_node->origin_id_;
        }
      }
    }
  }
  MS_LOG(ERROR) << "generate node dependency";
  // InitNodeDependency();
}

size_t AutoRecompute::GetCkptSize(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline) {
  size_t size = 0;
  for (auto id : ckpt_set) {
    for (auto t : arnode_list_[id]->output_tensors_) {
      bool add = std::any_of(t->destination_nodes_.begin(), t->destination_nodes_.end(),
                             [&](size_t tid) { return mark_set.find(tid) != mark_set.end() || tid > bdline; });
      if (add) {
        size += t->original_size_;
      }
    }
  }
  return size;
}

bool AutoRecompute::FindNextNode(const std::set<size_t> &ckpt_set, const std::set<size_t> &mark_set, size_t bdline,
                                 size_t &choose) {
  size_t max_size = 0;
  for (auto id : ckpt_set) {
    if (arnode_list_[id]->fix_) {
      continue;
    }
    size_t cur_size = 0;
    for (auto tensor : arnode_list_[id]->output_tensors_) {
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

bool AutoRecompute::HandleCurrentPeak(std::set<size_t> &ckpt_set, std::set<size_t> &mark_set, size_t bdline) {
  do {
    size_t current_size = GetCkptSize(ckpt_set, mark_set, bdline);
    if (current_size < dynamic_size_) {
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
  MS_LOG(ERROR) <<"bhwbwhbhwbbwhbhwbhwbhwbhwbhwbhw";
  std::vector<size_t> memory;
  memory.resize(arnode_list_.size());
  for (size_t i = 0; i < last_grad_; ++i) {
    if (mark_set.find(i) != mark_set.end() || arnode_list_[i]->grad_ || arnode_list_[i]->comm_) {
      continue;
    }
    auto node = arnode_list_[i];
    for (auto tensor : node->output_tensors_) {
      for (auto life = tensor->lifetime_.first; life <= tensor->lifetime_.second; ++life) {
        memory[life] += tensor->original_size_;
      }
    }
  }
  auto bdline = static_cast<size_t>(max_element(memory.begin(), memory.end()) - memory.begin());
  for (size_t i = 0; i < bdline; ++i) {
    if (mark_set.find(i) == mark_set.end()) {
      MS_LOG(ERROR) <<"ckpt nodes "<<arnode_list_[i]->origin_cnode_->fullname_with_scope();
      ckpt_set.insert(i);
    }
  }
  peak.first = bdline;
  peak.second = memory[bdline];
  MS_LOG(ERROR) <<"TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT";

}

void AutoRecompute::DoRecompute1() {
  auto ratio = MsContext::GetInstance()->get_param<float>(MS_CTX_AUTO_RECOMPUTE_RATIO);
  if (ratio >= 1 || ratio <= 0) {
    MS_LOG(ERROR) << "recompute ratio must be in range (0, 1).";
    return;
  }
  size_t mem_upper = static_cast<size_t>((1 - ratio) * dynamic_size_);
  MS_LOG(ERROR) << "ratio is " << ratio << " try to set memory upper " << mem_upper;
  dynamic_size_ = mem_upper;
  std::set<size_t> mark_set;
  do {
    std::set<size_t> ckpt_set;
    std::pair<size_t, size_t> peak;
    GetPeakInfo(mark_set, ckpt_set, peak);
    MS_LOG(ERROR) << "peak index " << peak.first << " peak size " << peak.second;
    if (peak.second < dynamic_size_) {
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
    auto &origin_cnode = arnode_list_[id]->origin_cnode_;
    origin_cnode->AddAttr(kAttrRecompute, MakeValue(true));
  }
}


std::vector <size_t> CalculatePeaks(const std::vector<size_t> &candidates,
                                                 size_t peak_num,
                                                 const std::vector<size_t> &memory) {
  size_t n = candidates.size();
  if(n < peak_num) {
    MS_LOG(EXCEPTION) << "error, the number of candidates peak is less than the number of peak num";
  }
  // dp[i][j] = min(dp[i - 1][k] + (candidates[j] - candidates[k + 1]))
  // dp[i][j] = min(dp[i - 1][k] - candidates[k + 1]) + candidates[j]
  MS_LOG(ERROR) << "calculate peaks info : " << peak_num << ' ' << n;
  for(auto i : candidates) {
    MS_LOG(ERROR) << "candidates i : " << i;
  }
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  std::vector < std::vector<int64_t> > dp(peak_num, std::vector<int64_t>(n, 1'000'000'000));
  std::vector < std::vector<int64_t> > pr(peak_num, std::vector<int64_t>(n, -1));
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  for(size_t i = 0; i < peak_num; i ++) {
    if(i == 0) {
      for(size_t j = 0; j < n; j ++) {
        dp[i][j] = candidates[j] - candidates[0];
      }
    }
    else {
      std::pair<int64_t, int64_t> min_value = {1'000'000'000, -1};
      for(size_t j = 0; j < n; j ++) {
        dp[i][j] = candidates[j] + min_value.first;
        pr[i][j] = min_value.second;
        if(j + 1 < n) {
          min_value = std::min(min_value, {dp[i - 1][j] - candidates[j + 1], j});
        }
      }
    }
  }
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  std::vector <size_t> cuts;
  std::vector <size_t> result;
  size_t k = n - 1;
  for(int i = peak_num - 1; i >= 0; i --) {
    MS_LOG(ERROR) << i << ' ' << k << ' ' << pr[i][k];
    cuts.push_back(k);
    k = pr[i][k];
  }
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  std::sort(cuts.begin(), cuts.end());
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  std::function<size_t(size_t, size_t)> GetAreaPeak = [&](size_t i, size_t j) {
    return max_element(memory.begin() + i, memory.begin() + j + 1) - memory.begin(); // [i, j]
  };
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  for(size_t i = 0; i < peak_num; i ++) {
    if(i == 0) {
      result.emplace_back(GetAreaPeak(0, candidates[cuts[i]]));
    }
    else {
      result.emplace_back(GetAreaPeak(candidates[cuts[i - 1]] + 1, candidates[cuts[i]]));
    }
  }
  return result;
}

size_t AutoRecompute::GetPeak(std::set<size_t> &mark_set, std::set<size_t> &ckpt_set,
                              size_t position) {
  std::vector<size_t> memory;
  memory.resize(arnode_list_.size());
  for (size_t i = 0; i < last_grad_; ++i) {
    if (mark_set.find(i) != mark_set.end() || arnode_list_[i]->grad_ || arnode_list_[i]->comm_) {
      continue;
    }
    auto node = arnode_list_[i];
    for (auto tensor : node->output_tensors_) {
      for (auto life = tensor->lifetime_.first; life <= tensor->lifetime_.second; ++life) {
        memory[life] += tensor->original_size_;
      }
    }
  }
  for (size_t i = 0; i < position; ++i) {
    if (mark_set.find(i) == mark_set.end()) {
      MS_LOG(ERROR) <<"ckpt nodes "<<arnode_list_[i]->origin_cnode_->fullname_with_scope();
      ckpt_set.insert(i);
    }
  }
  return memory[position];
}

size_t AutoRecompute::GetPeakNum(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(orders.cbegin(), orders.cend());
  if (parallel::ParallelContext::GetInstance()->pipeline_stage_split_num() == 1) {
    return 1;
  }
  MS_EXCEPTION_IF_NULL(parallel::g_device_manager);
  auto stage_num = parallel::g_device_manager->stage_num();
  auto stage_id = parallel::g_device_manager->stage_id();
  if (stage_id == stage_num - 1) {
    std::vector<CNodePtr> micro_interleaved_add_list;
    for (auto &cnode : origin_nodes_topological) {
      if (!IsPrimitiveCNode(cnode)) {
        continue;
      }
      if (GetCNodePrimitive(cnode)->HasAttr("micro_interleaved_add_flag")) {
        micro_interleaved_add_list.push_back(cnode);
      }
    }
    return micro_interleaved_add_list.size();
  } else {
    mindspore::HashMap<size_t, std::vector<CNodePtr>> pipeline_end_list_map;
    std::vector<size_t> micro_list;
    for (auto &cnode : origin_nodes_topological) {
      if (!IsPrimitiveCNode(cnode)) {
        continue;
      }
      if (IsBpropNode(cnode)) {
        continue;
      }
      if (!cnode->HasPrimalAttr(parallel::PIPELINE_END) || !cnode->HasPrimalAttr(parallel::MICRO)) {
        continue;
      }
      size_t pipeline_end = LongToSize(GetValue<int64_t>(cnode->GetPrimalAttr(parallel::PIPELINE_END)));
      size_t micro = LongToSize(GetValue<int64_t>(cnode->GetPrimalAttr(parallel::MICRO)));
      if (pipeline_end != micro) {
        continue;
      }
      if (pipeline_end_list_map.find(pipeline_end) == pipeline_end_list_map.end()) {
        pipeline_end_list_map[pipeline_end] = {cnode};
        micro_list.push_back(pipeline_end);
      } else {
        pipeline_end_list_map[pipeline_end].push_back(cnode);
      }
    }
    return micro_list.size() - (stage_num - stage_id - 1);
  }
}

void AutoRecompute::DoRecompute2(const FuncGraphPtr &graph) {
  auto ratio = MsContext::GetInstance()->get_param<float>(MS_CTX_AUTO_RECOMPUTE_RATIO);
  if (ratio >= 1 || ratio <= 0) {
    MS_LOG(ERROR) << "recompute ratio must be in range (0, 1).";
    return;
  }
  size_t mem_upper = static_cast<size_t>((1 - ratio) * dynamic_size_);
  MS_LOG(ERROR) << "ratio is " << ratio << " try to set memory upper " << mem_upper;
  dynamic_size_ = mem_upper;

  std::set<size_t> mark_set;

  std::vector<size_t> memory(arnode_list_.size());
  for (size_t i = 0; i < last_grad_; ++i) {
    if (mark_set.find(i) != mark_set.end() || arnode_list_[i]->grad_ || arnode_list_[i]->comm_) {
      continue;
    }
    auto node = arnode_list_[i];
    for (auto tensor : node->output_tensors_) {
      for (auto life = tensor->lifetime_.first; life <= tensor->lifetime_.second; ++life) {
        memory[life] += tensor->original_size_;
      }
    }
  }
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  size_t peak = *max_element(memory.begin(), memory.end());
  MS_LOG(ERROR) << "peak pair: " << static_cast<size_t>(max_element(memory.begin(), memory.end()) - memory.begin()) << ' ' << peak;
  std::vector <size_t> candidates;
  for(size_t i = 0; i < last_grad_; ++i) {
    if(memory[i] >= static_cast<size_t> (0.93 * static_cast<double>(peak))) {
      MS_LOG(ERROR) << "candidates info: " << i <<  ' ' << memory[i];
      candidates.emplace_back(i);
    }
  }
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  // size_t peak_num = parallel::ParallelContext::GetInstance()->pipeline_micro_size();
  size_t peak_num = GetPeakNum(graph);
  auto peaks = CalculatePeaks(candidates, peak_num, memory);
  MS_LOG(ERROR) << "1111111111111111111111111111111";
  for(size_t i = 0; i < peak_num; i ++) {
    std::set<size_t> ckpt_set;
    size_t height = GetPeak(mark_set, ckpt_set, peaks[i]);
    MS_LOG(ERROR) << "peak index " << peaks[i] << " peak size " << height;
    if (height < dynamic_size_) {
      MS_LOG(ERROR) << "The peak is lower than mem_upper";
      continue;
    }
    MS_LOG(ERROR) << "enter loop **********************************************";
    if (!HandleCurrentPeak(ckpt_set, mark_set, peaks[i])) {
      MS_LOG(ERROR) << "no new node can recompute, stop.";
      break;
    }
  }
  MS_LOG(ERROR) << "1111111111111111111111111111111";

  MS_LOG(ERROR) << "mark_set size " << mark_set.size();
  for (auto id : mark_set) {
    auto &origin_cnode = arnode_list_[id]->origin_cnode_;
    origin_cnode->AddAttr(kAttrRecompute, MakeValue(true));
  }
}

void AutoRecompute::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  if (std::any_of(orders.begin(), orders.end(), [&](auto &node) { return WithRecomputedScope(node); })) {
    MS_LOG(ERROR) << "some node has been set recompute by user, the auto recompute will be skipped.";
    return ;
  }
  if (!std::any_of(orders.begin(), orders.end(), [&](auto &node) { return IsBpropNode(node); })) {
    MS_LOG(ERROR) << "current graph is not a training graph, the auto recompute will be skipped.";
    return ;
  }
  // IsBpropNode Error?
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  CalStaticMemSize(graph);

  std::vector<CNodePtr> topo_nodes(orders.cbegin(), orders.cend());
  InitBasicInfo(mng, topo_nodes);
  DoRecompute2(graph);
}

}  // namespace opt
}  // namespace mindspore
