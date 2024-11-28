/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "pipeline/pynative/grad/jit/jit_adgrad.h"

#include <string>
#include <vector>
#include <memory>
#include <utility>
#include "pipeline/pynative/pynative_utils.h"
#include "include/common/utils/primitive_utils.h"
#include "pipeline/jit/ps/pass.h"
#include "ir/func_graph_cloner.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/structure_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "pipeline/jit/ps/pipeline.h"
#include "frontend/optimizer/fallback_rewriter.h"
namespace mindspore {
namespace pynative {
namespace {

// Optimizes the backpropagation function graph.
FuncGraphPtr OptimizeBpropBuilder(const FuncGraphPtr &bprop_func_graph) {
  auto resource = std::make_shared<pipeline::Resource>();
  resource->set_func_graph(bprop_func_graph);
  auto manager = resource->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(bprop_func_graph);
  pipeline::JitBpropGraphPass(resource, true);
  (void)mindspore::opt::RewriterAfterOptA(resource->func_graph(), resource);
  return resource->func_graph();
}

void PlantFuncGradBpropGraphDout(const FuncGraphPtr &graph, bool do_dout_plant, size_t dout_index,
                                 const abstract::AbstractBasePtr &out_abstract) {
  MS_EXCEPTION_IF_NULL(graph);
  if (!do_dout_plant) {
    return;
  }
  if (const size_t param_size = graph->parameters().size(); param_size <= dout_index) {
    MS_LOG(EXCEPTION) << "Invalid dout index for bprop_func_graph: " << graph->ToString()
                      << " , total param size: " << param_size << " , dout_index: " << dout_index;
  }
  // Plant dout tuple or dict
  // Parameters for bprop graph: {original_inputs, dout}
  if (out_abstract->isa<abstract::AbstractSequence>()) {
    PyNativeAlgo::Common::ProcessTupleParam(graph, dout_index);
  } else if (out_abstract->isa<abstract::AbstractDictionary>()) {
    PyNativeAlgo::Common::ProcessDictParam(graph, dout_index);
  }
}

bool IsPrimitive(const AnfNodePtr &node) {
  auto cnode = dyn_cast_ptr<CNode>(node);
  if (cnode == nullptr || cnode->size() == 0) {
    return false;
  }
  const auto &input = cnode->input(0);
  MS_EXCEPTION_IF_NULL(input);
  auto prim = GetValuePtr<Primitive>(input);
  return prim != nullptr;
}

}  // namespace

void JitAdGrad::Init() {
  basic_graph_ = std::make_shared<FuncGraph>();
  basic_graph_->debug_info()->set_name("bprop_builder");

  // Generate bprop function: basic_graph_(inputs, dout) ==> dins
  // (result, bprop) = fprop_graph_(inputs)
  AnfNodePtrList fprop_app_inputs{NewValueNode(fprop_graph_)};
  for (size_t index = 0; index < input_abs_.size(); ++index) {
    auto param = basic_graph_->add_parameter();
    param->set_abstract(input_abs_[index]);
    auto value = input_value_[index];
    if (value->isa<tensor::BaseTensor>()) {
      const auto &tensor = value->cast<tensor::BaseTensorPtr>();
      if (tensor->is_parameter()) {
        param->set_default_param(tensor);
      }
    }
    (void)fprop_app_inputs.emplace_back(param);
  }
  // Get bprop from fprop_fg, it is 2nd output of fprop_fg
  auto fprop_app = basic_graph_->NewCNode(fprop_app_inputs);
  auto get_bprop = basic_graph_->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), fprop_app, NewValueNode(static_cast<int64_t>(kIndex1))});

  // (df, dinputs) = bprop(dout)
  // Get dinputs from calling bprop funcgraph
  AnfNodePtrList node_list{get_bprop};
  auto dout = basic_graph_->add_parameter();
  dout->set_abstract(out_abs_);
  (void)node_list.emplace_back(dout);
  auto call_bprop = basic_graph_->NewCNode(node_list);
  AnfNodePtrList actual_out{NewValueNode(prim::kPrimMakeTuple)};
  for (size_t i = 0; i < input_abs_.size(); ++i) {
    // Index 0 env, skip
    auto out =
      basic_graph_->NewCNode({NewValueNode(prim::kPrimTupleGetItem), call_bprop, NewValueNode(SizeToLong(i + 1))});
    (void)actual_out.emplace_back(out);
  }
  basic_graph_->set_output(basic_graph_->NewCNode(actual_out));
  PyNativeAlgo::Common::DumpGraphIR("opt_before.ir", basic_graph_);

  if (!need_reuse_forward_node_) {
    return;
  }

  // Find necessary sub fprop graphs
  auto primal_fg_iter = fprop_graph_->transforms().find("primal");
  if (primal_fg_iter == fprop_graph_->transforms().end()) {
    return;
  }
  auto primal_fg = primal_fg_iter->second.func_graph();
  MS_EXCEPTION_IF_NULL(primal_fg);
  for (const auto &node : TopoSort(basic_graph_->return_node(), SuccDeeperSimple)) {
    auto k_fg = GetValueNode<FuncGraphPtr>(node);
    if (!k_fg) {
      continue;
    }
    const auto &primal_cnode_iter = k_fg->transforms().find("primal_cnode");
    if (primal_cnode_iter == k_fg->transforms().end()) {
      continue;
    }
    const auto &primal_cnode = primal_cnode_iter->second.primal_cnode();
    MS_EXCEPTION_IF_NULL(primal_cnode);
    if (!IsPrimitive(primal_cnode) || primal_cnode->func_graph() != primal_fg ||
        IsPrimitiveCNode(primal_cnode, prim::kPrimStopGradient) ||
        IsPrimitiveCNode(primal_cnode, prim::kPrimUpdateState)) {
      continue;
    }
    const auto &prim_abstract = primal_cnode->abstract();
    if (!prim_abstract || !prim_abstract->isa<abstract::AbstractTensor>()) {
      continue;
    }
    MS_LOG(DEBUG) << "Reuse forward output node: " << primal_cnode->DebugString()
                  << ", with index: " << fprop_sub_fgs_.size();
    (void)fprop_sub_fgs_.emplace_back(k_fg);
    (void)replace_nodes_.emplace_back(primal_cnode);
    (void)replace_nodes_abs_.emplace_back(prim_abstract);
  }
  MS_LOG(INFO) << "Finish init generating basic bprop func graph for " << fprop_graph_->ToString() << ", there are "
               << fprop_sub_fgs_.size() << " forward nodes could be reused.";
}

FuncGraphPtr JitAdGrad::GenerateBpropGraph() {
  if (need_reuse_forward_node_) {
    auto back_manager = Manage({basic_graph_}, false);
    size_t index = 0;
    for (const auto &k_fg : fprop_sub_fgs_) {
      auto param = basic_graph_->add_parameter();
      auto forward_output_node = k_fg->output()->cast<CNodePtr>()->input(kIndex1);
      back_manager->Replace(forward_output_node, param);
      param->set_abstract(replace_nodes_abs_[index++]);
    }
  }
  return basic_graph_;
}

FuncGraphPtr JitAdGrad::GenerateForwardGraph(const FuncGraphPtr &jit_forward_graph) {
  if (!need_reuse_forward_node_) {
    return jit_forward_graph;
  }
  auto primal_fg_iter = fprop_graph_->transforms().find("primal");
  if (primal_fg_iter == fprop_graph_->transforms().end()) {
    return jit_forward_graph;
  }
  auto primal_fg = primal_fg_iter->second.func_graph();
  PyNativeAlgo::Common::DumpGraphIR("primal_graph.ir", primal_fg);

  for (size_t index = 0; index < input_abs_.size(); ++index) {
    auto param = primal_fg->parameters()[index]->cast<ParameterPtr>();
    param->set_abstract(input_abs_[index]);
    auto value = input_value_[index];
    if (value->isa<tensor::BaseTensor>()) {
      const auto &tensor = value->cast<tensor::BaseTensorPtr>();
      if (tensor->is_parameter()) {
        param->set_default_param(tensor);
      }
    }
  }

  MS_LOG(INFO) << "Start appending reused nodes to forward graph output.";
  // {Primal_fg(inputs) = foward_result} ==> {Primal_fg(inputs) = (foward_result, reused nodes)}
  // Get original output node and abstract, and merge original output node and used forward nodes to return node.
  auto original_output_node = primal_fg->output();
  MS_EXCEPTION_IF_NULL(original_output_node);
  AnfNodePtrList fprop_forward_outputs{NewValueNode(prim::kPrimMakeTuple), original_output_node};
  fprop_forward_outputs.insert(fprop_forward_outputs.end(), replace_nodes_.begin(), replace_nodes_.end());
  auto merge_node = primal_fg->NewCNode(std::move(fprop_forward_outputs));
  primal_fg->set_output(merge_node);
  MS_LOG(INFO) << "Finish appending reused nodes to forward graph output.";
  return OptimizeBpropBuilder(primal_fg);
}

void JitAdGrad::set_forward_output_abs(const abstract::AbstractBasePtr &forward_abs, bool do_dout_plant) {
  if (basic_graph_->parameters().empty()) {
    return;
  }
  auto input_value_size = input_value_.size();
  auto &dout_param = basic_graph_->parameters()[input_value_size];
  dout_param->set_abstract(forward_abs);
  PlantFuncGradBpropGraphDout(basic_graph_, do_dout_plant, input_value_size, forward_abs);
}

}  // namespace pynative
}  // namespace mindspore
