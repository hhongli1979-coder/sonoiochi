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
#include "backend/optimizer/pass/fuse_base.h"

#include <memory>
#include <string>
#include <algorithm>
#include <unordered_set>
#include <map>
#include <set>
#include <vector>
#include <queue>

#include "frontend/operator/ops.h"
#include "utils/utils.h"
#include "ir/graph_utils.h"
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "debug/anf_ir_dump.h"
#include "ir/func_graph_cloner.h"
#include "backend/kernel_compiler/oplib/oplib.h"

namespace mindspore {
namespace opt {
kernel::FusionType GetFusionType(const std::string &pattern) {
  auto iter = fusion_type_maps.find(pattern);
  if (iter == fusion_type_maps.end()) {
    MS_LOG(INFO) << "Illegal fusion pattern: " << pattern;
    return kernel::FusionType::UNKNOWN_FUSION_TYPE;
  }
  return iter->second;
}

void FuseGraphKernelInfo::Init(const CNodePtr &fuse_node) {
  fuse_nodes_.clear();
  fuse_nodes_.push_back(fuse_node);
  fuse_node_ = fuse_node;
  fusion_type_ = kernel::FusionType::OPAQUE;
  if (AnfAlgo::IsGraphKernel(fuse_node_)) {
    auto fg = AnfAlgo::GetCNodeFuncGraphPtr(fuse_node_);
    InitWithGraphKernelNode(fg);
  } else if (IsPrimitiveCNode(fuse_node_)) {
    graph_kernel_name_ = AnfAlgo::GetCNodePrimitive(fuse_node_)->name();
    auto op_info_ptr = kernel::OpLib::FindOp(graph_kernel_name_, kernel::kAKG);
    if (op_info_ptr != nullptr) {
      fusion_type_ = GetFusionType(op_info_ptr->fusion_type());
    }
    cal_step_num_ = 1;
  } else {
    cal_step_num_ = 0;
    graph_kernel_name_ = "";
  }
}

void FuseGraphKernelInfo::InitWithGraphKernelNode(const FuncGraphPtr &fg) {
  auto mng = fg->manager();
  if (mng == nullptr) {
    mng = Manage(fg, false);
    fg->set_manager(mng);
  }
  auto const &nodes = fg->nodes();
  fusion_type_ = kernel::FusionType::ELEMWISE;
  cal_step_num_ = 0;
  for (auto node : nodes) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      continue;
    }
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (prim != nullptr) {
      auto op_info_ptr = kernel::OpLib::FindOp(prim->name(), kernel::kAKG);
      if (op_info_ptr == nullptr) {
        continue;
      }
      cal_step_num_++;
      auto prim_fusion_type = GetFusionType(op_info_ptr->fusion_type());
      if (prim_fusion_type == kernel::FusionType::CONVLUTION) {
        fusion_type_ = prim_fusion_type;
        return;
      }

      if (prim_fusion_type > fusion_type_) {
        fusion_type_ = prim_fusion_type;
      }
    }
  }
  auto fg_attr = fg->get_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL);
  if (fg_attr != nullptr) {
    auto fg_name = GetValue<std::string>(fg_attr);
    graph_kernel_name_ = fg_name;
  }
}

void FuseGraphKernelInfo::InsertFuseNode(const CNodePtr &node, bool is_forward) {
  FuseGraphKernelInfo cur_graph_kernel;
  cur_graph_kernel.Init(node);
  cal_step_num_ += cur_graph_kernel.cal_step_num_;
  if (cur_graph_kernel.GetGraphKernelFusionType() == kernel::FusionType::CONVLUTION ||
      cur_graph_kernel.GetGraphKernelFusionType() > fusion_type_) {
    fusion_type_ = cur_graph_kernel.GetGraphKernelFusionType();
  }
  if (is_forward) {
    fuse_nodes_.push_front(node);
    graph_kernel_name_ = cur_graph_kernel.GetGraphKernelName() + "_" + graph_kernel_name_;
  } else {
    fuse_nodes_.push_back(node);
    graph_kernel_name_ += "_" + cur_graph_kernel.GetGraphKernelName();
  }
}

void FuseBase::Fuse() {
  MS_EXCEPTION_IF_NULL(kernel_graph_);
  auto mng = kernel_graph_->manager();
  if (mng == nullptr) {
    mng = Manage(kernel_graph_, true);
    kernel_graph_->set_manager(mng);
  }

  graph_kernel_info_ = new FuseGraphKernelInfo();
  MS_EXCEPTION_IF_NULL(graph_kernel_info_);
  mng_ = mng;
  Init();
  auto todos = GetToDoList();
  std::unordered_set<AnfNodePtr> has_fused_ops;
  for (auto iter = todos.cbegin(); iter != todos.cend(); ++iter) {
    if (has_fused_ops.count(*iter) != 0) {
      continue;
    }
    fuse_cnode_ = *iter;
    graph_kernel_info_->Init(fuse_cnode_);
    auto fuse_nodes = FindFuseCNodes(fuse_cnode_);
    if (fuse_nodes.size() <= 1) {
      continue;
    }
    FuseNodes(fuse_nodes);
    for (auto fuse_node : fuse_nodes) {
      has_fused_ops.insert(fuse_node);
    }
  }
}

std::vector<AnfNodePtr> FuseBase::FindFuseCNodes(const CNodePtr &cnode) {
  // Search fusable nodes according input direction.
  auto include_func_forward = std::bind(&FuseBase::IncludeFusedNodeForward, this, std::placeholders::_1);
  auto used_nodes = DeepLinkedGraphSearch(cnode, include_func_forward);
  std::reverse(used_nodes.begin(), used_nodes.end());
  // Search fusable nodes according output direction.
  auto include_func_backward = std::bind(&FuseBase::IncludeFusedNodeBackward, this, std::placeholders::_1);
  auto user_nodes = DeepUsersSearch(cnode, include_func_backward, cnode->func_graph()->manager());

  used_nodes.insert(used_nodes.end(), user_nodes.begin() + 1, user_nodes.end());
  if (used_nodes.size() > 1) {
    used_nodes = RemoveCircle(used_nodes);
  }
  TopoSortForNodeList(&used_nodes);
  return used_nodes;
}

IncludeType FuseBase::IncludeFusedNodeForward(const AnfNodePtr &node) {
  if (this->fuse_cnode_ == node) {
    return FOLLOW;
  }

  if (!node->isa<CNode>()) {
    return EXCLUDE;
  }

  bool is_fuse = IsForwardFused(node);
  if (is_fuse) {
    auto cnode = node->cast<CNodePtr>();
    graph_kernel_info_->InsertFuseNode(cnode, true);
  }
  return is_fuse ? FOLLOW : EXCLUDE;
}

IncludeType FuseBase::IncludeFusedNodeBackward(const AnfNodePtr &node) {
  if (this->fuse_cnode_ == node) {
    return FOLLOW;
  }

  if (!node->isa<CNode>()) {
    return EXCLUDE;
  }

  bool is_fuse = IsBackwardFused(node);
  if (is_fuse) {
    auto cnode = node->cast<CNodePtr>();
    graph_kernel_info_->InsertFuseNode(cnode, false);
  }
  return is_fuse ? FOLLOW : EXCLUDE;
}

bool FuseBase::CheckCircle(const std::set<AnfNodePtr> &fused_op_set, const AnfNodePtr &check_node,
                           std::set<AnfNodePtr> *cached_unconnected_set) {
  if (!check_node->isa<CNode>() || AnfAlgo::IsGraphKernel(check_node)) {
    return false;
  }

  auto cnode = check_node->cast<CNodePtr>();
  const auto &inputs = cnode->inputs();
  // there is a input not in fused_op_set, but the input depends on the fused_op_set
  bool has_circle = false;
  for (auto input : inputs) {
    if (input->isa<CNode>() && !fused_op_set.count(input)) {
      std::set<AnfNodePtr> done;
      std::vector<AnfNodePtr> todos = {input};
      while (!todos.empty()) {
        auto node = todos.back();
        todos.pop_back();
        if (done.count(node) || cached_unconnected_set->count(node)) {
          continue;
        }

        done.insert(node);
        if (fused_op_set.count(node)) {
          has_circle = true;
          break;
        }

        if (node->isa<CNode>()) {
          auto cnode_ptr = node->cast<CNodePtr>();
          for (auto it : cnode_ptr->inputs()) {
            if (it->isa<CNode>()) {
              todos.push_back(it);
            }
          }
        }
      }

      if (has_circle) {
        return true;
      }
      cached_unconnected_set->insert(done.begin(), done.end());
    }
  }

  return false;
}

std::vector<AnfNodePtr> FuseBase::RemoveCircle(const std::vector<AnfNodePtr> &fused_op, bool is_backward) {
  std::set<AnfNodePtr> cached_unconnected_set;
  std::set<AnfNodePtr> fused_op_set(fused_op.begin(), fused_op.end());
  auto include = [&fused_op_set](const AnfNodePtr &node) {
    if (fused_op_set.count(node)) {
      return FOLLOW;
    }
    return EXCLUDE;
  };
  for (auto iter = fused_op.rbegin(); iter != fused_op.rend(); ++iter) {
    bool has_circle = CheckCircle(fused_op_set, *iter, &cached_unconnected_set);
    // delete the circle node and the node which depend on the circle node in fused op
    if (has_circle) {
      auto mng = (*iter)->func_graph()->manager();
      std::vector<AnfNodePtr> erase_nodes;
      if (is_backward) {
        erase_nodes = DeepUsersSearch(*iter, include, mng);
      } else {
        erase_nodes = DeepLinkedGraphSearch(*iter, include);
      }
      for (auto erase_node : erase_nodes) {
        fused_op_set.erase(erase_node);
      }
    }
  }

  std::vector<AnfNodePtr> res;
  for (auto node : fused_op) {
    if (fused_op_set.count(node)) {
      res.push_back(node);
    }
  }
  return res;
}

void FuseBase::TopoSortForNodeList(std::vector<AnfNodePtr> *lst) {
  if (lst->size() < 2) {
    return;
  }

  std::vector<AnfNodePtr> res;
  std::set<AnfNodePtr> node_sets(lst->begin(), lst->end());
  std::map<AnfNodePtr, std::set<AnfNodePtr>> ins;
  std::map<AnfNodePtr, std::set<AnfNodePtr>> outs;
  std::queue<AnfNodePtr> q;
  for (auto node : *lst) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    for (auto input : cnode->inputs()) {
      if (!node_sets.count(input)) {
        continue;
      }
      // out_degree
      outs[input].insert(node);
      // in_degree
      ins[node].insert(input);
    }
    if (!ins.count(node)) {
      ins[node] = {};
    }
  }

  for (auto p : ins) {
    if (p.second.size() == 0) {
      q.push(p.first);
    }
  }

  while (!q.empty()) {
    auto node = q.front();
    q.pop();
    res.push_back(node);
    if (!outs.count(node)) {
      continue;
    }
    for (auto out : outs[node]) {
      if (!ins.count(out)) {
        continue;
      }
      ins[out].erase(node);
      if (ins[out].size() == 0) {
        q.push(out);
      }
    }
  }

  lst->assign(res.begin(), res.end());
}
AnfNodePtr FuseBase::CreateNewFuseCNode(const std::shared_ptr<session::KernelGraph> &kernel_graph,
                                        const FuncGraphPtr &fg, const AnfNodePtrList &inputs,
                                        const AnfNodePtrList &outputs, KernelType kernel_type) {
  auto func_node = NewValueNode(fg);
  std::vector<AnfNodePtr> fn_inputs;
  fn_inputs.push_back(func_node);
  fn_inputs.insert(fn_inputs.end(), inputs.begin(), inputs.end());
  auto fuse_cnode = kernel_graph->NewCNode(fn_inputs);
  // Set output abstract
  if (outputs.size() > 1) {
    std::vector<AbstractBasePtr> out_specs;
    for (size_t i = 0; i < outputs.size(); ++i) {
      out_specs.push_back(outputs[i]->abstract());
    }
    auto out_spec = std::make_shared<abstract::AbstractTuple>(out_specs);
    fuse_cnode->set_abstract(out_spec);
  } else {
    fuse_cnode->set_abstract(outputs[0]->abstract());
  }
  // Set parameter abstract.
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto kernel_with_index = AnfAlgo::VisitKernel(inputs[i], 0);
    auto input_abs = GetOutputAbstract(kernel_with_index.first, kernel_with_index.second);
    fg->parameters()[i]->set_abstract(input_abs);
    if (fuse_phase_ == kFusePhaseBeforeKernelSelect) {
      fg->parameters()[i]->set_kernel_info(std::make_shared<device::KernelInfo>());
    }
    std::string parameter_name = "input_" + std::to_string(i);
    auto para = fg->parameters()[i]->cast<ParameterPtr>();
    para->set_name(parameter_name);
  }
  // Set kernel info.
  if (fuse_phase_ == kFusePhaseAfterKernelSelect) {
    std::vector<std::string> graph_input_format;
    std::vector<TypeId> graph_input_type;
    std::vector<std::string> graph_output_format;
    std::vector<TypeId> graph_output_type;
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto kernel_with_index = AnfAlgo::VisitKernel(inputs[i], 0);
      auto input_format = AnfAlgo::GetOutputFormat(kernel_with_index.first, kernel_with_index.second);
      graph_input_format.push_back(input_format);
      auto input_type = AnfAlgo::GetOutputDeviceDataType(kernel_with_index.first, kernel_with_index.second);
      graph_input_type.push_back(input_type);
      auto input_abs = GetOutputAbstract(kernel_with_index.first, kernel_with_index.second);
      fg->parameters()[i]->set_abstract(input_abs);
      fg->parameters()[i]->set_kernel_info(std::make_shared<device::KernelInfo>());
      kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
      builder.SetOutputsFormat({input_format});
      builder.SetOutputsDeviceType({input_type});
      AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), fg->parameters()[i].get());
    }
    auto new_outputs = outputs;
    if (outputs.size() == 1 && AnfAlgo::IsGraphKernel(outputs[0])) {
      std::vector<AnfNodePtr> real_outs;
      if (IsMakeTupleOut(outputs[0], &real_outs)) {
        new_outputs = real_outs;
      }
    }
    for (size_t i = 0; i < new_outputs.size(); ++i) {
      auto kernel_with_index = AnfAlgo::VisitKernel(new_outputs[i], 0);
      auto output_format = AnfAlgo::GetOutputFormat(kernel_with_index.first, kernel_with_index.second);
      auto output_type = AnfAlgo::GetOutputDeviceDataType(kernel_with_index.first, kernel_with_index.second);
      graph_output_format.push_back(output_format);
      graph_output_type.push_back(output_type);
    }
    kernel::KernelBuildInfo::KernelBuildInfoBuilder graph_info_builder;
    graph_info_builder.SetInputsFormat(graph_input_format);
    graph_info_builder.SetInputsDeviceType(graph_input_type);
    graph_info_builder.SetOutputsFormat(graph_output_format);
    graph_info_builder.SetOutputsDeviceType(graph_output_type);
    graph_info_builder.SetProcessor(kernel::Processor::AICORE);
    graph_info_builder.SetKernelType(kernel_type);
    graph_info_builder.SetFusionType(kernel::FusionType::OPAQUE);
    auto graph_selected_info = graph_info_builder.Build();
    AnfAlgo::SetSelectKernelBuildInfo(graph_selected_info, fuse_cnode.get());
  }
  return fuse_cnode;
}

void FuseBase::ReplaceNewFuseCNode(const std::shared_ptr<session::KernelGraph> &kernel_graph,
                                   const AnfNodePtr &new_fuse_cnode, const AnfNodePtrList &outputs) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto mng = kernel_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  // single out
  if (outputs.size() == 1) {
    mng->Replace(outputs[0], new_fuse_cnode);
    return;
  }

  std::vector<AnfNodePtr> fn_inputs;
  for (size_t out_idx = 0; out_idx < outputs.size(); out_idx++) {
    AnfNodePtrList real_outs;
    // not make tuple out, replace
    if (!IsMakeTupleOut(outputs[out_idx], &real_outs)) {
      fn_inputs.clear();
      fn_inputs.push_back(NewValueNode(prim::kPrimTupleGetItem));
      fn_inputs.push_back(new_fuse_cnode);
      fn_inputs.push_back(NewValueNode(MakeValue(SizeToInt(out_idx))));
      auto new_out = kernel_graph->NewCNode(fn_inputs);
      new_out->set_abstract(outputs[out_idx]->abstract());
      mng->Replace(outputs[out_idx], new_out);
      continue;
    }

    // the out is make tuple , modify the get_item node's value
    auto users = mng->node_users()[outputs[out_idx]];
    for (auto &user : users) {
      auto use_node = user.first;
      if (use_node->isa<CNode>() && (IsPrimitiveCNode(use_node, prim::kPrimTupleGetItem))) {
        auto get_item_cnode = use_node->cast<CNodePtr>();
        auto value_input = get_item_cnode->input(kInputNodeOutputIndexInTupleGetItem);
        MS_EXCEPTION_IF_NULL(value_input);
        auto value_node = value_input->cast<ValueNodePtr>();
        MS_EXCEPTION_IF_NULL(value_node);
        int item_idx = GetValue<int>(value_node->value());
        int new_item_idx = SizeToInt(out_idx) + item_idx;
        fn_inputs.clear();
        fn_inputs.push_back(NewValueNode(prim::kPrimTupleGetItem));
        fn_inputs.push_back(new_fuse_cnode);
        fn_inputs.push_back(NewValueNode(new_item_idx));
        auto new_out = kernel_graph->NewCNode(fn_inputs);
        new_out->set_abstract(get_item_cnode->abstract());
        mng->Replace(get_item_cnode, new_out);
      }
    }
  }
}

AbstractBasePtr FuseBase::GetOutputAbstract(const AnfNodePtr &node, size_t output_idx) {
  auto out_spec = node->abstract();
  if (out_spec->isa<abstract::AbstractTuple>()) {
    return out_spec->cast<abstract::AbstractTuplePtr>()->elements()[output_idx];
  }
  return out_spec;
}

bool FuseBase::IsMakeTupleOut(const AnfNodePtr &out, AnfNodePtrList *real_outs) {
  if (IsPrimitiveCNode(out, prim::kPrimMakeTuple)) {
    auto &inputs = out->cast<CNodePtr>()->inputs();
    for (size_t i = 1; i < inputs.size(); ++i) {
      real_outs->push_back(inputs[i]);
    }
    return true;
  }

  if (AnfAlgo::GetCNodeFuncGraphPtr(out) != nullptr) {
    auto fg = AnfAlgo::GetCNodeFuncGraphPtr(out);
    auto fg_out = fg->output();
    if (IsPrimitiveCNode(fg_out, prim::kPrimMakeTuple)) {
      auto inputs = fg_out->cast<CNodePtr>()->inputs();
      for (size_t i = 1; i < inputs.size(); ++i) {
        real_outs->push_back(inputs[i]);
      }
      return true;
    }
  }
  return false;
}

}  // namespace opt
}  // namespace mindspore
