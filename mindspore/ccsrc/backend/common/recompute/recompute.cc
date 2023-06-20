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
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ir/dtype/type.h"
#include "mindspore/core/ir/dtype.h"
#include "runtime/hardware/device_type.h"
#include "backend/common/optimizer/helper.h"
#include "include/common/utils/recompute_helper.h"
#include "mindspore/core/ir/anf.h"
#include "mindspore/core/ir/manager.h"
#include "runtime/device/kernel_runtime.h"

namespace mindspore {
namespace auto_recompute {
bool Recompute::Run(const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_LOG(INFO) << "Start Auto-RecomputeV2 algorithm";
  // Extract simple graph from execution order
  InitBasicInfo(kernel_graph.get());
  bool is_exist_bp =
    std::any_of(cnode_list_.begin(), cnode_list_.end(), [&](auto arnode) { return arnode->is_bp_node; });
  if (!is_exist_bp) {
    MS_LOG(WARNING) << "no need recompute";
    return false;
  }
  MarkNotRecomputeNode();
  DoRecompute(kernel_graph);
  kernel_graph->SetExecOrderByDefault();
  auto orders = kernel_graph->execution_order();
  InsertCommonRecomputedNodes(kernel_graph, orders);
  kernel_graph->SetExecOrderByDefault();
  MS_LOG(INFO) << "Finish Auto-RecomputeV2";
  return true;
}

void Recompute::InitBasicInfo(const session::KernelGraph *graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  auto target = context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  if (target == kAscendDevice) {
    auto somas_ptr = somas::SomasManager::Instance().GetSomas(device::DeviceType::kAscend);
    std::vector<SomasNodePtr> nodes_list;
    std::vector<SomasTensorPtr> tensors_list;
    somas_ptr->GetGraphInfoForRecompute(*graph, nodes_list, tensors_list);
    for (auto stensor : tensors_list) {
      auto tensor = std::make_shared<ARTensor>(stensor);
      tensor_list_.push_back(tensor);
    }
    for (auto snode : nodes_list) {
      auto node = std::make_shared<ARNode>(snode, tensor_list_);
      cnode_list_.push_back(node);
    }
  } else {
    return;
  }
  auto &kernel_cnodes = (graph->subgraph_multi_call()) ? graph->mem_reuse_exec_order() : graph->execution_order();
  if (kernel_cnodes.size() != cnode_list_.size()) {
    MS_LOG(EXCEPTION) << "recompute somas error";
  }
  for (size_t i = 0; i < kernel_cnodes.size(); ++i) {
    cnode_list_[i]->origin_cnode_ = kernel_cnodes[i];
    if (IsBpropNode(kernel_cnodes[i])) {
      cnode_list_[i]->is_bp_node = true;
      cnode_list_[i]->cannot_recompute = true;
    }
  }
  for (size_t i = 0; i < kernel_cnodes.size(); ++i) {
    if (IsBpropNode(kernel_cnodes[i])) {
      first_grad_ = i;
      break;
    }
  }
  InitNodeDependency();
}

void Recompute::InitNodeDependency() {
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

void Recompute::MarkNotRecomputeNode() {
  for (auto &cnode : cnode_list_) {
    if (CanNotRecomputed(cnode->origin_cnode_)) {
      cnode->cannot_recompute = true;
    }
  }
}

size_t Recompute::FindRange() {
  std::vector<size_t> lift;
  lift.resize(cnode_list_.size());
  for (size_t i = 0; i < cnode_list_.size(); ++i) {
    for (auto t : cnode_list_[i]->output_tensors_) {
      for (auto s = t->lifetime_.start_; s <= t->lifetime_.end_; ++s) {
        lift[s] += t->aligned_size_;
      }
    }
  }
  size_t num_forward = 0;
  for (size_t i = 0; i < cnode_list_.size(); ++i) {
    if (lift[num_forward] <= lift[i]) {
      num_forward = i;
    }
  }
  return num_forward;
}

size_t Recompute::GetCkptSize(std::set<size_t> &ckpt_set) {
  size_t size = 0;
  for (auto id : ckpt_set) {
    for (auto t : cnode_list_[id]->output_tensors_) {
      bool add = std::any_of(t->destination_nodes_.begin(), t->destination_nodes_.end(),
                             [&](size_t tid) { return ckpt_set.find(tid) == ckpt_set.end(); });
      if (add) {
        size += t->aligned_size_;
      }
    }
  }
  return size;
}

size_t Recompute::FindNextNode(std::set<size_t> &ckpt_set, std::set<size_t> &mark_set) {
  size_t target_id = num_forward_ + 1;
  size_t max_size = 0;
  for (auto id : ckpt_set) {
    if (cnode_list_[id]->cannot_recompute) {
      continue;
    }
    size_t cur_size = 0;
    for (auto tensor : cnode_list_[id]->output_tensors_) {
      auto res = std::any_of(
        tensor->destination_nodes_.begin(), tensor->destination_nodes_.end(),
        [&](size_t output_id) { return mark_set.find(output_id) != mark_set.end() || output_id > first_grad_; });
      if (res) {
        cur_size += tensor->aligned_size_;
      }
    }
    if (cur_size > max_size) {
      max_size = cur_size;
      target_id = id;
    }
  }
  return target_id;
}

bool Recompute::DoRecompute(const KernelGraphPtr &kernel_graph) {
  num_forward_ = FindRange();
  MS_LOG(WARNING) << "num_forward_ is " << num_forward_;
  MS_LOG(WARNING) << "first_grad_ is " << first_grad_;
  for (size_t i = first_grad_; i < cnode_list_.size(); ++i) {
    auto &ori_cnode = cnode_list_[i]->origin_cnode_;
    ori_cnode->AddAttr("in_grad", MakeValue(true));
  }
  std::string thold_str = common::GetEnv("thold");
  if (thold_str == "") {
    MS_LOG(EXCEPTION) << "thold must be set";
  }
  size_t thold = atoll(thold_str.c_str());
  MS_LOG(WARNING) << "thold is " << thold;
  auto somas_ptr = somas::SomasManager::Instance().GetSomas(device::DeviceType::kAscend);
  size_t somas_peak = somas_ptr->MockPeakForRecompute(*kernel_graph);
  if (somas_peak <= thold) {
    MS_LOG(WARNING) << "somas_peak " << somas_peak << " less than thold, no deed recompute.";
    return true;
  }
  size_t diff = somas_peak - thold;
  MS_LOG(WARNING) << "diff is " << thold;
  std::set<size_t> ckpt_set;
  std::set<size_t> mark_set;
  for (size_t i = 0; i <= num_forward_; ++i) {
    ckpt_set.insert(i);
  }
  size_t ckpt_size = GetCkptSize(ckpt_set);
  size_t init_size = ckpt_size;
  MS_LOG(WARNING) << "init_size is " << init_size;
  while (ckpt_size >= init_size || init_size - ckpt_size < diff) {
    MS_LOG(WARNING) << "ckpt set size is " << ckpt_set.size() << " ckpt_size is " << ckpt_size;
    auto node_id = FindNextNode(ckpt_set, mark_set);
    if (node_id > num_forward_) {
      MS_LOG(ERROR) << "can not find a solution.";
      break;
    }
    ckpt_set.erase(node_id);
    mark_set.insert(node_id);
    ckpt_size = GetCkptSize(ckpt_set);
  }
  for (auto id : mark_set) {
    auto &origin_cnode = cnode_list_[id]->origin_cnode_;
    origin_cnode->AddAttr(kAttrRecompute, MakeValue(true));
  }
  return true;
}
}  // namespace auto_recompute
}  // namespace mindspore
