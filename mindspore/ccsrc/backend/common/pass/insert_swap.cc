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

#include "backend/common/pass/insert_swap.h"

#include <set>

#include "include/backend/anf_runtime_algorithm.h"
#include "include/backend/optimizer/helper.h"
#include "include/common/debug/anf_ir_dump.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "ops/framework_ops.h"
#include "utils/heterogeneous_info_manager.h"

namespace mindspore {
namespace opt {
bool InsertSwap::Run(const FuncGraphPtr &graph) {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->get_param<bool>(MS_CTX_ENABLE_MEM_OFFLOAD)) {
    return false;
  }
  Init(graph);
  //1. Insert SwapIn and SwapOut for offloaded parameter.
  bool changed = HandleParameter();

  //2. Insert SwapOut and SwapIn for offloaded activation.
  changed = HandleActivation() || changed;

  //3. Execution order by default
  kernel_graph_->SetExecOrderByDefault();

#ifdef ENABLE_DUMP_IR
  bool save_graphs = ms_context->CanDump(kIntroductory);
  if (save_graphs) {
    std::string file_name = "hwopt_d_after_insert_swap_graph_" + std::to_string(kernel_graph_->graph_id()) + ".ir";
    DumpIR(file_name, graph, true, kWholeStack);
  }
#endif

  return changed;
}

void InsertSwap::Init(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  func_graph_ = graph;
  kernel_graph_ = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph_);
}

bool InsertSwap::ParamNeedOffload(const ParameterPtr &parameter, size_t *param_size) {
  if (!parameter->has_default()) {
    return false;
  }
  // Get type size of parameter.
  auto param_abstract = parameter->abstract();
  auto type = param_abstract->GetType();
  if (!type->isa<TensorType>()) {
    MS_LOG(INFO) << "Parameter " << parameter->fullname_with_scope() << " is not a Tensor, skip.";
    return false;
  }
  const auto data_type_size = GetDataTypeSize(type->cast<TensorTypePtr>()->element()->type_id());

  auto shape = parameter->abstract()->GetShape()->GetShapeVector();
  const auto num = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<>());
  *param_size = num * data_type_size;
  // TODO tanghuikang: judge whether the parameter is offloaded.
  return *param_size > 10240;
}

void InsertSwap::CollectOffloadedParameter() {
  const auto &execution_order = kernel_graph_->execution_order();
  for (size_t execution_idx = 0; execution_idx < execution_order.size(); ++execution_idx) {
    auto cnode = execution_order[execution_idx];
    MS_EXCEPTION_IF_NULL(cnode);
    const size_t input_size = common::AnfAlgo::GetInputTensorNum(cnode);
    for (size_t idx = 1; idx <= input_size; ++idx) {
      auto kernel_with_index = common::AnfAlgo::VisitKernelWithReturnType(cnode->input(idx), 0,true);
      auto input = kernel_with_index.first;
      if (input == nullptr || !input->isa<Parameter>()) {
        continue;
      }
      auto parameter = input->cast<ParameterPtr>();
      size_t param_size = 0;
      if (!ParamNeedOffload(parameter, &param_size)) {
        continue;
      }
      const auto is_side_effect = common::AnfAlgo::HasNodeAttr(GRAPH_FLAG_SIDE_EFFECT_MEM, cnode) &&
                                   common::AnfAlgo::GetNodeAttr<bool>(cnode, GRAPH_FLAG_SIDE_EFFECT_MEM);
      ParameterUser user{cnode, idx, execution_idx, param_size, is_side_effect};
      MS_LOG(INFO) << "Offloaded parameter is used by " << cnode->fullname_with_scope() << ", input index: " << idx
                   << ", kernel execution order: " << execution_idx << ", side effect: " << is_side_effect;
      offloaded_parameters_[parameter].emplace_back(user);
    }
  }
}

CNodePtr InsertSwap::InsertParamSwapIn(const ParameterPtr &parameter, const ParameterUser &user, int64_t swap_key) {
  // Create Depend node before SwapIn to control the execution order of SwapIn
  auto value = MakeValue(std::make_shared<tensor::Tensor>(user.execution_order_));
  MS_EXCEPTION_IF_NULL(value);
  auto placehold = kernel_graph_->NewValueNode(value);
  MS_EXCEPTION_IF_NULL(placehold);
  const auto pre_load_execution_order = user.execution_order_ > load_lead_ ?  user.execution_order_ - load_lead_ : 0;
  auto pre_node = kernel_graph_->execution_order()[pre_load_execution_order];
  MS_EXCEPTION_IF_NULL(pre_node);
  std::vector<AnfNodePtr> swapin_depend_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                                 placehold, pre_node};
  auto swapin_depend_node = func_graph_->NewCNode(swapin_depend_input);
  MS_EXCEPTION_IF_NULL(swapin_depend_node);
  swapin_depend_node->set_scope(user.user_node_->scope());
  swapin_depend_node->set_abstract(placehold->abstract());

  // Create SwapIn node
  std::vector<AnfNodePtr> swap_in_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSwapIn->name())), swapin_depend_node};
  auto swap_in_node = func_graph_->NewCNode(swap_in_inputs);
  MS_EXCEPTION_IF_NULL(swap_in_node);
  swap_in_node->set_scope(user.user_node_->scope());
  swap_in_node->set_abstract(parameter->abstract());
  swap_in_node->AddAttr(kAttrSwapKey, MakeValue(swap_key));
  swap_in_node->AddAttr(kAttrSwapTemporarily, MakeValue(false));
  swap_in_node->AddAttr(kAttrSwapSize, MakeValue(user.param_size_));

  // Set SwapIn as input of user node.
  user.user_node_->set_input(user.input_index_, swap_in_node);
  MS_LOG(INFO) << "Add SwapIn node[" << swap_in_node->DebugString() << "] for " << user.input_index_
               << "th input of " << user.user_node_->fullname_with_scope() << ". Input depend node: "
               << swapin_depend_node->DebugString();
  return swap_in_node;
}

void InsertSwap::InsertParamSwapOut(const ParameterUser &user, const CNodePtr &swap_in, int64_t swap_key) {
  // Create Depend node before SwapOut so that SwapOut will be executed after user node.
  std::vector<AnfNodePtr> input_depend_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                                swap_in, user.user_node_};
  auto input_depend_node = kernel_graph_->NewCNode(input_depend_input);
  MS_EXCEPTION_IF_NULL(input_depend_node);
  input_depend_node->set_scope(user.user_node_->scope());
  input_depend_node->set_abstract(swap_in->abstract());

  // Create SwapOut node
  std::vector<AnfNodePtr> swap_out_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSwapOut->name())), input_depend_node};
  auto swap_out_node = kernel_graph_->NewCNode(swap_out_inputs);
  MS_EXCEPTION_IF_NULL(swap_out_node);
  swap_out_node->set_scope(user.user_node_->scope());
  swap_out_node->AddAttr(kAttrSwapKey, MakeValue(swap_key));
  swap_out_node->AddAttr(kAttrSwapTemporarily, MakeValue(false));
  swap_out_node->AddAttr(kAttrSwapSize, MakeValue(user.param_size_));

  // Create Depend node after SwapOut so that SwapOut will be executed before the next execution node after user node.
  auto next_node = kernel_graph_->get_return();
  const auto &execution_order = kernel_graph_->execution_order();
  if (user.execution_order_ + 1 < execution_order.size()) {
    next_node = execution_order[user.execution_order_ + 1];
  }
  MS_EXCEPTION_IF_NULL(next_node);
  auto next_node_first_input = next_node->input(1);
  MS_EXCEPTION_IF_NULL(next_node_first_input);
  std::vector<AnfNodePtr> output_depend_input = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                                 next_node_first_input, swap_out_node};
  auto output_depend_node = kernel_graph_->NewCNode(output_depend_input);
  MS_EXCEPTION_IF_NULL(output_depend_node);
  output_depend_node->set_scope(user.user_node_->scope());
  output_depend_node->set_abstract(next_node_first_input->abstract());
  next_node->set_input(1, output_depend_node);
  MS_LOG(INFO) << "Add SwapOut node[" << swap_out_node->DebugString() << "] for " << user.input_index_
               << "th input of " << user.user_node_->fullname_with_scope() << ". Input depend node: "
               << input_depend_node->DebugString() << ". Output depend node: " << output_depend_node->DebugString();
}

bool InsertSwap::HandleParameter() {
  CollectOffloadedParameter();
  bool changed = false;
  struct SwapOutInfo {
    ParameterUser user_;
    CNodePtr swap_in_;
    int64_t swap_key_;
  };
  std::vector<SwapOutInfo> swap_out_to_insert;
  for (const auto &iter : offloaded_parameters_) {
    auto parameter = iter.first;
    MS_EXCEPTION_IF_NULL(parameter);
    const auto swap_key = HeterogeneousInfoManager::GetInstance().GetOffloadParameterSwapKey(parameter);
    auto parameter_abstract = parameter->abstract();
    for (const auto &user : iter.second) {
      auto swap_in = InsertParamSwapIn(parameter, user, swap_key);
      if (user.side_effect_) {
        SwapOutInfo swap_out_info{user, swap_in, swap_key};
        swap_out_to_insert.emplace_back(swap_out_info);
      }
      changed = true;
    }
  }
  // Next node after SwapOut's input may be set to SwapIn, so insert SwapOut after all SwapIn nodes are inserted.
  for (const auto &swap_out_info : swap_out_to_insert) {
    InsertParamSwapOut(swap_out_info.user_, swap_out_info.swap_in_, swap_out_info.swap_key_);
  }
  return changed;
}

bool InsertSwap::HandleActivation() {
  return false;
}

}
}