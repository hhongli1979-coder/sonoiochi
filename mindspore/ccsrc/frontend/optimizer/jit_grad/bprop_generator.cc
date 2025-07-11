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

#include "frontend/optimizer/jit_grad/bprop_generator.h"

#include <algorithm>
#include "mindspore/core/include/ir/func_graph.h"
#include "mindspore/core/include/ir/func_graph_cloner.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/structure_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "pipeline/jit/ps/resource_base.h"
#include "include/common/pynative/common_utils.h"
#include "pipeline/jit/ps/pass.h"
#include "pipeline/jit/ps/action.h"
#include "frontend/optimizer/irpass/check_invalid_view_inplace_dout.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"

namespace mindspore {
namespace opt {
namespace {
static const std::vector<PrimitivePtr> unreused_prim_list = {
  prim::kPrimStopGradient, prim::kPrimUpdateState,      prim::kPrimMirror,
  prim::kPrimVirtualDiv,   prim::kPrimMutable,          prim::kPrimInsertGradientOf,
  prim::kPrimHookBackward, prim::kPrimCellBackwardHook, prim::kPrimPrintShapeType};

// Renormalize the forward function graph.
FuncGraphPtr OptimizeForwardGraph(const FuncGraphPtr &func_graph) {
  auto resource = std::make_shared<pipeline::Resource>();
  resource->set_func_graph(func_graph);
  auto manager = resource->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(func_graph);
  abstract::AbstractBasePtrList args_abs;
  const auto &parameters = func_graph->parameters();
  (void)std::transform(parameters.begin(), parameters.end(), std::back_inserter(args_abs),
                       [](const AnfNodePtr &p) -> AbstractBasePtr { return p->abstract(); });
  MS_LOG(INFO) << "Start renormalizing for graph: " << func_graph->ToString();
  FuncGraphPtr new_fg = pipeline::Renormalize(resource, func_graph, args_abs);
  MS_EXCEPTION_IF_NULL(new_fg);
  MS_LOG(INFO) << "Finish renormalizing for graph: " << func_graph->ToString();
  return new_fg;
}

// Optimizes the bprop function graph using certain passes
FuncGraphPtr OptimizeBpropGraph(const FuncGraphPtr &bprop_func_graph) {
  pipeline::ResourcePtr resource = std::make_shared<pipeline::Resource>();
  resource->set_func_graph(bprop_func_graph);
  auto manager = resource->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->AddFuncGraph(bprop_func_graph);
  auto after_opt_bg = pipeline::JitBpropGraphPass(resource, true);
  return after_opt_bg;
}

bool IsUnSupportPrim(const AnfNodePtr &node) {
  auto cnode = dyn_cast_ptr<CNode>(node);
  if (cnode == nullptr) {
    return true;
  }
  const auto &input = cnode->input(0);
  MS_EXCEPTION_IF_NULL(input);
  if (!GetValuePtr<Primitive>(input)) {
    return true;
  }
  return std::any_of(unreused_prim_list.begin(), unreused_prim_list.end(),
                     [&input](const auto &primitive) { return IsPrimitive(input, primitive); });
}

bool IsValidAbstract(const AbstractBasePtr &prim_abstract) {
  if (prim_abstract == nullptr) {
    return false;
  } else if (prim_abstract->isa<abstract::AbstractRefTensor>()) {
    const auto ref_abs = prim_abstract->cast_ptr<abstract::AbstractRefTensor>();
    MS_EXCEPTION_IF_NULL(ref_abs);
    return !ref_abs->is_view() && !ref_abs->is_inplace();
  } else if (prim_abstract->isa<abstract::AbstractTensor>()) {
    return true;
  } else if (prim_abstract->isa<abstract::AbstractSequence>()) {
    const auto &elements = prim_abstract->cast<abstract::AbstractSequencePtr>()->elements();
    return std::all_of(elements.begin(), elements.end(),
                       [](const AbstractBasePtr &element) { return IsValidAbstract(element); });
  }
  return false;
}

void ClearFuncGraphCNodeAbstract(const FuncGraphPtr &func_graph) {
  std::vector<AnfNodePtr> nodes = TopoSort(func_graph->get_return(), SuccDeeperSimple);
  for (const auto &node : nodes) {
    if (node == nullptr || node->isa<Parameter>() || node->isa<mindspore::ValueNode>()) {
      continue;
    }
    const AbstractBasePtr &prev_inferred = node->abstract();
    // Keep previous inferred value for parameter and ValueNode if the inferred value is not AbstractFunction.
    if (prev_inferred != nullptr && prev_inferred->isa<abstract::AbstractFunction>()) {
      continue;
    }
    node->set_abstract(nullptr);
  }
}

void PlantFuncGradBpropGraphDout(const FuncGraphPtr &graph, size_t dout_index,
                                 const abstract::AbstractBasePtr &out_abstract) {
  MS_EXCEPTION_IF_NULL(graph);
  if (const size_t param_size = graph->parameters().size(); param_size <= dout_index) {
    MS_LOG(EXCEPTION) << "Invalid dout index for bprop_func_graph: " << graph->ToString()
                      << " , total param size: " << param_size << " , dout_index: " << dout_index;
  }
  // Plant dout tuple or dict
  // Parameters for bprop graph: {original_inputs, dout}
  if (out_abstract->isa<abstract::AbstractSequence>()) {
    pynative::CommonUtils::ProcessTupleParam(graph, dout_index);
  } else if (out_abstract->isa<abstract::AbstractDictionary>()) {
    pynative::CommonUtils::ProcessDictParam(graph, dout_index);
  }
}

bool JitOutputHasDict(const abstract::AbstractBasePtr &abs) {
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractDictionary>()) {
    return true;
  }
  if (abs->isa<abstract::AbstractSequence>()) {
    const auto &abs_sequence = abs->cast<abstract::AbstractSequencePtr>();
    return std::any_of(abs_sequence->elements().begin(), abs_sequence->elements().end(),
                       [](const abstract::AbstractBasePtr &item) { return JitOutputHasDict(item); });
  }
  return false;
}

bool WithRecomputedScope(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  auto full_name_with_scope = node->fullname_with_scope();
  return full_name_with_scope.find(kAttrRecompute) == 0;
}

bool HasRecomputedScope(const CNodePtr &node) {
  // Exclude nodes without recompute scope
  if (!WithRecomputedScope(node)) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto recompute_attr = cnode->GetAttr(kAttrRecompute);
  return recompute_attr != nullptr && recompute_attr->isa<BoolImm>() && GetValue<bool>(recompute_attr);
}
}  // namespace

void BpropGenerator::Init() {
  // Generate final bprop : dins = bprop_graph_(inputs, dout)
  bprop_graph_ = std::make_shared<FuncGraph>();
  bprop_graph_->debug_info()->set_name("bprop_builder");
  // Get bprop from fprop_app, it is 2nd output of fprop_app
  // (result, bprop) = fprop_graph_(inputs)
  AnfNodePtrList fprop_app_inputs{NewValueNode(fprop_graph_)};
  const auto &input_args = primal_graph_->parameters();
  size_t input_args_size = input_args.size();
  for (size_t index = 0; index < input_args_size; ++index) {
    auto param = bprop_graph_->add_parameter();
    param->set_abstract(input_args[index]->abstract());
    (void)fprop_app_inputs.emplace_back(param);
  }
  auto fprop_app = bprop_graph_->NewCNode(fprop_app_inputs);
  auto get_bprop = bprop_graph_->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), fprop_app, NewValueNode(static_cast<int64_t>(kIndex1))});
  auto dout = bprop_graph_->add_parameter();
  auto forward_output = primal_graph_->output();
  MS_EXCEPTION_IF_NULL(forward_output);
  auto out_abs = forward_output->abstract();
  MS_EXCEPTION_IF_NULL(out_abs);
  dout->set_abstract(out_abs);
  auto call_bprop = bprop_graph_->NewCNode({get_bprop, dout});

  // Get din for every input and set output
  AnfNodePtrList actual_out{NewValueNode(prim::kPrimMakeTuple)};
  for (size_t i = 0; i < input_args_size; ++i) {
    // Index 0 env, skip
    auto out =
      bprop_graph_->NewCNode({NewValueNode(prim::kPrimTupleGetItem), call_bprop, NewValueNode(SizeToLong(i + 1))});
    (void)actual_out.emplace_back(out);
  }
  bprop_graph_->set_output(bprop_graph_->NewCNode(actual_out));
  PlantFuncGradBpropGraphDout(bprop_graph_, input_args_size, out_abs);
  ClearFuncGraphCNodeAbstract(bprop_graph_);

  if (!need_reuse_forward_node_) {
    return;
  }

  // Check whether top cell do recompute
  bool top_cell_do_recompute = primal_graph_->has_flag(kTopCellWithRecompute);

  // Find necessary sub fprop graphs
  for (const auto &node : TopoSort(bprop_graph_->return_node(), SuccDeeperSimple)) {
    // Check fprop graph for each prim
    auto k_fg = GetValueNode<FuncGraphPtr>(node);
    if (!k_fg) {
      continue;
    }
    if (k_fg->has_flag(opt::irpass::kFlagNeedCheckViewInplaceDoutBprop)) {
      bprop_graph_->set_flag(opt::irpass::kFlagNeedCheckViewInplaceDoutBprop, true);
    }
    ReuseCustomBpropForwardOutput(k_fg, primal_graph_);
    ReusePrimalCNode(k_fg, primal_graph_, top_cell_do_recompute);
  }
  MS_LOG(INFO) << "Finish init generating basic bprop func graph for " << bprop_graph_->ToString() << ", there are "
               << fprop_sub_fgs_.size() << " forward nodes could be reused.";
}

FuncGraphPtr BpropGenerator::GenerateBpropGraph() {
  bprop_origin_param_size_ = bprop_graph_->parameters().size();
  if (need_reuse_forward_node_) {
    auto bprop_manager = Manage({bprop_graph_}, false);
    size_t index = 0;
    for (const auto &k_fg : fprop_sub_fgs_) {
      auto param = bprop_graph_->add_parameter();
      auto output_cnode = k_fg->output()->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(output_cnode);
      auto forward_output_node = output_cnode->input(kIndex1);
      (void)bprop_manager->Replace(forward_output_node, param);
      param->set_abstract(replace_nodes_abs_[index++]);
    }
  }
  // Cache original bprop graph to do invalid view inplace dout check
  if (bprop_graph_->has_flag(opt::irpass::kFlagNeedCheckViewInplaceDoutBprop)) {
    auto check_invalid_dout_level = common::GetCompileConfig("CHECK_INVALID_VIEW_INPLACE_DOUT_LEVEL");
    if (check_invalid_dout_level == "" || check_invalid_dout_level == opt::irpass::kCheckDoutLevelSceneOne) {
      bprop_graph_before_opt_ = BasicClone(bprop_graph_);
    }
    bprop_graph_->erase_flag(opt::irpass::kFlagNeedCheckViewInplaceDoutBprop);
  }
  return OptimizeBpropGraph(bprop_graph_);
}

FuncGraphPtr BpropGenerator::GetBpropGraphBeforeOpt() { return bprop_graph_before_opt_; }

void BpropGenerator::EraseUnusedReuseCNode(const FuncGraphPtr &bprop_fg) {
  if (!need_reuse_forward_node_) {
    return;
  }
  MS_EXCEPTION_IF_NULL(bprop_fg);
  auto manager = Manage({bprop_fg}, false);
  auto params = bprop_fg->parameters();
  auto node_users = manager->node_users();
  AnfNodePtrList new_params;
  // Erase unused forward_reused params after bprop_sub_fg expanded
  for (size_t index = 0; index < params.size(); ++index) {
    auto param = params[index];
    // Add original forward inputs and dout
    if (index < bprop_origin_param_size_) {
      (void)new_params.emplace_back(param);
      continue;
    }
    // Add params have actual users in bprop fg
    auto use_node_size = node_users[param].size();
    if (use_node_size != 0) {
      (void)new_params.emplace_back(param);
    } else {
      MS_LOG(DEBUG) << "Unused primal cnode in bprop graph: "
                    << replace_nodes_[index - bprop_origin_param_size_]->DebugString();
      size_t origin_reuse_index = index - bprop_origin_param_size_;
      replace_nodes_[origin_reuse_index] = nullptr;
      replace_nodes_abs_[origin_reuse_index] = nullptr;
      fprop_sub_fgs_[origin_reuse_index] = nullptr;
    }
  }
  bprop_fg->set_parameters(new_params);
}

FuncGraphPtr BpropGenerator::GenerateForwardGraph() {
  if (!need_reuse_forward_node_) {
    return primal_graph_;
  }
  auto original_output_node = primal_graph_->output();
  MS_EXCEPTION_IF_NULL(original_output_node);
  auto original_output_abs = original_output_node->abstract();
  MS_EXCEPTION_IF_NULL(original_output_abs);
  // Modified output as {prim::kPrimMakeTuple, original_output, reused_nodes}
  AnfNodePtrList fprop_forward_outputs{NewValueNode(prim::kPrimMakeTuple), original_output_node};
  AbstractBasePtrList modified_output_abs{original_output_abs};
  for (const auto &cur_node : replace_nodes_) {
    if (cur_node) {
      (void)fprop_forward_outputs.emplace_back(cur_node);
      (void)modified_output_abs.emplace_back(cur_node->abstract());
    }
  }
  auto merge_node = primal_graph_->NewCNode(std::move(fprop_forward_outputs));
  merge_node->set_abstract(std::make_shared<abstract::AbstractTuple>(modified_output_abs));
  primal_graph_->set_output(merge_node);
  MS_LOG(INFO) << "Finish appending reused nodes to forward graph output.";
  if (JitOutputHasDict(original_output_abs)) {
    primal_graph_->set_flag(kHasDictOutput, true);
  }
  return OptimizeForwardGraph(primal_graph_);
}

void BpropGenerator::ReusePrimalCNode(const FuncGraphPtr &k_fg, const FuncGraphPtr &top_fg,
                                      bool top_cell_do_recompute) {
  // Find primal cnode for this fprop
  const auto &primal_cnode_iter = k_fg->transforms().find("primal_cnode");
  if (primal_cnode_iter == k_fg->transforms().end()) {
    return;
  }
  // Filter control flow graph and unsupported prim
  const auto &primal_cnode = primal_cnode_iter->second.primal_cnode();
  MS_EXCEPTION_IF_NULL(primal_cnode);
  if (primal_cnode->func_graph() != top_fg || IsUnSupportPrim(primal_cnode)) {
    return;
  }
  // Do not reuse recompute sub cell's cnode
  if (!top_cell_do_recompute && HasRecomputedScope(primal_cnode)) {
    MS_LOG(DEBUG) << "Need recompute cnode: " << primal_cnode->DebugString();
    return;
  }
  // Process primal abstract
  const auto &prim_abstract = primal_cnode->abstract();
  if (!IsValidAbstract(prim_abstract)) {
    return;
  }
  MS_LOG(INFO) << "Reuse forward output node: " << primal_cnode->DebugString()
               << ", with index: " << fprop_sub_fgs_.size();
  (void)fprop_sub_fgs_.emplace_back(k_fg);
  (void)replace_nodes_.emplace_back(primal_cnode);
  (void)replace_nodes_abs_.emplace_back(prim_abstract);
}

void BpropGenerator::ReuseCustomBpropForwardOutput(const FuncGraphPtr &k_fg, const FuncGraphPtr &top_fg) {
  const auto &forward_fg_iter = k_fg->transforms().find("custom_bprop_primal");
  if (forward_fg_iter == k_fg->transforms().end()) {
    return;
  }
  auto primal_forward_fg = forward_fg_iter->second.func_graph();
  for (auto node : TopoSort(top_fg->output())) {
    if (node == nullptr || !node->isa<CNode>()) {
      continue;
    }
    auto forward_output = node->cast<CNodePtr>();
    if (GetValueNode<FuncGraphPtr>(forward_output->input(0)) != primal_forward_fg) {
      continue;
    }
    auto &forward_output_abs = forward_output->abstract();
    MS_EXCEPTION_IF_NULL(forward_output_abs);
    MS_LOG(INFO) << "Reuse custom bprop's forward output node: " << forward_output->DebugString()
                 << ", with index: " << fprop_sub_fgs_.size();
    (void)fprop_sub_fgs_.emplace_back(k_fg);
    (void)replace_nodes_.emplace_back(forward_output);
    (void)replace_nodes_abs_.emplace_back(forward_output_abs);
  }
}
}  // namespace opt
}  // namespace mindspore
