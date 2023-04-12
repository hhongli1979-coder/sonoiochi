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

#include "plugin/device/ascend/optimizer/format_type/insert_trans_data_v2.h"
#include <memory>
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "mindspore/core/ops/core_ops.h"
#include "include/backend/kernel_info.h"
#include "include/backend/optimizer/helper.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kAttrTransDataInsertDone = "TransDataInsertDone";
}  // namespace
std::string GetTransOpName(const std::string &spec_format) {
  std::string trans_opname = (spec_format == kOpFormat_FRACTAL_ZN_RNN || spec_format == kOpFormat_ND_RNN_BIAS)
                               ? prim::kPrimTransDataRNN->name()
                               : prim::kPrimTransData->name();
  return trans_opname;
}

CNodePtr InsertTransDataV2::CreateNewCNode(const std::vector<AnfNodePtr> &new_inputs, const CNodePtr &orig_node,
                                           const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto new_op = NewCNode(new_inputs, func_graph, {orig_node});
  new_op->set_abstract(orig_node->abstract());
  new_op->set_scope(orig_node->scope());
  AnfAlgo::SetSelectKernelBuildInfo(AnfAlgo::GetSelectKernelBuildInfo(orig_node), new_op.get());
  return new_op;
}

AnfNodePtr InsertTransDataV2::CreateTransData(const AnfNodePtr &input_node, const AnfNodePtr &orig_node,
                                              const FuncGraphPtr &func_graph, const std::string &src_format,
                                              const std::string &dst_format, size_t idx, bool is_output,
                                              int64_t groups) {
  MS_EXCEPTION_IF_NULL(input_node);
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> trans_inputs;
  auto sp_format = src_format != kOpFormat_DEFAULT ? src_format : dst_format;
  auto trans_name = GetTransOpName(sp_format);
  auto prim = std::make_shared<Primitive>(trans_name);
  (void)trans_inputs.emplace_back(NewValueNode(prim));
  (void)trans_inputs.emplace_back(input_node);
  auto trans_data = NewCNode(trans_inputs, func_graph, {input_node});
  trans_data->set_abstract(input_node->abstract());

  // input's info
  auto reshape_type =
    is_output ? AnfAlgo::GetOutputReshapeType(orig_node, idx) : AnfAlgo::GetInputReshapeType(orig_node, idx);
  auto type_id =
    is_output ? AnfAlgo::GetOutputDeviceDataType(orig_node, idx) : AnfAlgo::GetInputDeviceDataType(orig_node, idx);
  RefreshKernelBuildInfo(kernel_select_, src_format, dst_format, trans_data, reshape_type, type_id);
  trans_data->set_scope(orig_node->scope());

  if (sp_format == kOpFormat_FRAC_Z && groups != 1 &&
      !common::AnfAlgo::HasNodeAttr(kAttrFracZGroup, trans_data->cast<CNodePtr>())) {
    common::AnfAlgo::SetNodeAttr(kAttrGroups, MakeValue(groups), trans_data);
    common::AnfAlgo::SetNodeAttr(kAttrFracZGroup, MakeValue(groups), trans_data);
  }

  auto node_with_index = common::AnfAlgo::VisitKernel(input_node, 0);
  MS_EXCEPTION_IF_NULL(node_with_index.first);
  auto real_input = node_with_index.first;
  if (real_input->isa<Parameter>()) {
    SetGroupAttr(real_input->cast<ParameterPtr>(), input_node, trans_data, dst_format);
  }
  return trans_data;
}

std::vector<AnfNodePtr> InsertTransDataV2::TryInsertTransOp(const CNodePtr &orig_node, const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> new_inputs = {common::AnfAlgo::GetCNodePrimitiveNode(orig_node)};
  size_t in_num = common::AnfAlgo::GetInputNum(orig_node);
  bool need_trans_data = false;
  for (size_t i = 0; i < in_num; i++) {
    const auto &input_node = common::AnfAlgo::GetInputNode(orig_node, i);
    if (HasAbstractMonad(input_node)) {
      // No transfer for monad inputs.
      (void)new_inputs.emplace_back(input_node);
      continue;
    }
    if (AnfUtils::IsRealKernel(input_node) &&
        AnfAlgo::GetOutputKernelObjectType(input_node, 0) == kernel::KernelObjectType::TUPLE) {
      MS_LOG(INFO) << "The output's ObjectType is TUPLE, can not insert TransData yet, skip it. Node: "
                   << input_node->fullname_with_scope();
      (void)new_inputs.emplace_back(input_node);
      continue;
    }
    const auto &prev_output_format = AnfAlgo::GetPrevNodeOutputFormat(orig_node, i);
    const auto &input_format = AnfAlgo::GetInputFormat(orig_node, i);

    if ((IsOneOfHWSpecialFormat(prev_output_format) || IsOneOfHWSpecialFormat(input_format)) &&
        (prev_output_format != input_format)) {
      auto trans_data = CreateTransData(input_node, orig_node, func_graph, prev_output_format, input_format, i);
      (void)new_inputs.emplace_back(trans_data);
      need_trans_data = true;
      continue;
    }
    (void)new_inputs.emplace_back(input_node);
  }
  if (!need_trans_data) {
    new_inputs.clear();
  }
  return new_inputs;
}

void InsertTransDataV2::InsertTransDataForOutput(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &mg,
                                                 const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(mg);
  MS_EXCEPTION_IF_NULL(node);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  if (!AnfUtils::IsRealKernel(node) || !node->isa<CNode>()) {
    MS_LOG(WARNING) << "Only insert for real node, but got: " << node->fullname_with_scope();
    return;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (common::AnfAlgo::HasNodeAttr(kAttrTransDataInsertDone, cnode) &&
      common::AnfAlgo::GetNodeAttr<bool>(cnode, kAttrTransDataInsertDone)) {
    MS_LOG(INFO) << "TransData insert Done, no need insert, skip! " << cnode->fullname_with_scope();
    return;
  }

  auto out_num = AnfAlgo::GetOutputElementNum(node);
  if (out_num == 0) {
    return;
  }
  // single output
  if (out_num == 1 && node->kernel_info() != nullptr && !common::AnfAlgo::IsTupleOutput(node)) {
    auto out_format = AnfAlgo::GetOutputFormat(node, 0);
    if (IsOneOfHWSpecialFormat(out_format)) {
      common::AnfAlgo::SetNodeAttr(kAttrTransDataInsertDone, MakeValue(true), node);
      auto trans_data = CreateTransData(node, node, func_graph, out_format, kOpFormat_DEFAULT, 0, true);
      if (kernel_graph->IsInternalOutput(node, 0)) {
        kernel_graph->ReplaceInternalOutput(node, trans_data);
      }
      (void)mg->Replace(node, trans_data);
    }
    return;
  }
  // multi output
  auto update_states = common::AnfAlgo::GetUpdateStateUsers(mg, node);
  for (auto &update_state : update_states) {
    mg->SetEdge(update_state.first, update_state.second, node);
  }
  const auto &all_users = mg->node_users()[node];
  if (all_users.empty()) {
    return;
  }
  for (const auto &node_index : all_users) {
    const AnfNodePtr &output = node_index.first;
    MS_EXCEPTION_IF_NULL(output);
    if (!IsPrimitiveCNode(output, prim::kPrimTupleGetItem)) {
      MS_LOG(WARNING) << "Next op of multi output node should be a TupleGetItem, but got: " << output->DebugString()
                      << ", skip!";
      continue;
    }
    auto get_item = output->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(get_item);
    auto index_node = get_item->input(kInputNodeOutputIndexInTupleGetItem);
    MS_EXCEPTION_IF_NULL(index_node);
    auto value_node = index_node->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(value_node);
    auto out_index = static_cast<size_t>(GetValue<int64_t>(value_node->value()));
    auto out_format = AnfAlgo::GetOutputFormat(node, out_index);
    if (IsOneOfHWSpecialFormat(out_format)) {
      auto trans_data = CreateTransData(get_item, node, func_graph, out_format, kOpFormat_DEFAULT, out_index, true);
      (void)mg->Replace(get_item, trans_data);
    }
  }
  common::AnfAlgo::SetNodeAttr(kAttrTransDataInsertDone, MakeValue(true), node);
}

void InsertTransDataV2::InsertTransDataForNetOutput(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &mg) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(mg);
  auto out = func_graph->output();
  MS_EXCEPTION_IF_NULL(out);
  if (!out->isa<CNode>()) {
    MS_LOG(INFO) << "Net output is not a cnode, skip insert TransData. " << out->DebugString();
    return;
  }
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  AnfNodePtr output_node = out;
  if (!AnfUtils::IsRealKernel(out)) {
    auto kernel_with_idx = common::AnfAlgo::VisitKernel(out, 0);
    output_node = kernel_with_idx.first;
  }
  size_t outputs_num = AnfAlgo::GetOutputElementNum(output_node);
  if (outputs_num == 0) {
    return;
  }
  // single output
  if (outputs_num == 1 && !common::AnfAlgo::IsTupleOutput(output_node) && output_node->kernel_info() != nullptr) {
    auto out_format = AnfAlgo::GetOutputFormat(output_node, 0);
    if (out_format != kOpFormat_DEFAULT) {
      auto trans_data = CreateTransData(output_node, output_node, func_graph, out_format, kOpFormat_DEFAULT, 0, true);
      if (kernel_graph->IsInternalOutput(output_node, 0)) {
        kernel_graph->ReplaceInternalOutput(output_node, trans_data);
      }
      (void)mg->Replace(output_node, trans_data);
    }
    return;
  }
  // multi output
  auto update_states = common::AnfAlgo::GetUpdateStateUsers(mg, output_node);
  for (auto &update_state : update_states) {
    mg->SetEdge(update_state.first, update_state.second, output_node);
  }
  const auto &all_users = mg->node_users()[output_node];
  if (all_users.empty()) {
    return;
  }
  for (const auto &node_index : all_users) {
    const AnfNodePtr &output = node_index.first;
    MS_EXCEPTION_IF_NULL(output);
    if (!IsPrimitiveCNode(output, prim::kPrimTupleGetItem)) {
      MS_LOG(WARNING) << "Next op of multi output node should be a TupleGetItem, but got: " << output->DebugString()
                      << ", skip!";
      continue;
    }
    auto get_item = output->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(get_item);
    auto index_node = get_item->input(kInputNodeOutputIndexInTupleGetItem);
    MS_EXCEPTION_IF_NULL(index_node);
    auto value_node = index_node->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(value_node);
    auto out_index = static_cast<size_t>(GetValue<int64_t>(value_node->value()));
    auto out_format = AnfAlgo::GetOutputFormat(output_node, out_index);
    if (out_format != kOpFormat_DEFAULT) {
      auto trans_data =
        CreateTransData(get_item, output_node, func_graph, out_format, kOpFormat_DEFAULT, out_index, true);
      (void)mg->Replace(get_item, trans_data);
    }
  }
}

void InsertTransDataV2::DealOutput(const FuncGraphPtr &graph, const FuncGraphManagerPtr &mg, const AnfNodePtr &node) {
  if (AnfUtils::IsRealKernel(node)) {
    InsertTransDataForOutput(graph, mg, node);
    return;
  }
  const std::vector<PrimitivePtr> visit_type = {prim::kPrimTupleGetItem};
  auto in_num = common::AnfAlgo::GetInputTensorNum(node);
  for (size_t i = 0; i < in_num; i++) {
    auto input_node = common::AnfAlgo::GetInputNode(node->cast<CNodePtr>(), i);
    if (common::AnfAlgo::CheckPrimitiveType(input_node, prim::kPrimMakeTuple)) {
      DealOutput(graph, mg, input_node);
    }
    auto tuple_get_item = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0, false, visit_type).first;
    const auto &tuple_users = mg->node_users()[tuple_get_item];
    if (tuple_users.empty() ||
        std::any_of(tuple_users.begin(), tuple_users.end(), [](const std::pair<AnfNodePtr, int> &v) {
          return !AnfUtils::IsRealKernel(v.first);
        })) {
      continue;
    }
    auto real_node = common::AnfAlgo::VisitKernel(tuple_get_item, 0).first;
    MS_EXCEPTION_IF_NULL(real_node);
    InsertTransDataForOutput(graph, mg, real_node);
  }
}

bool InsertTransDataV2::Run(const FuncGraphPtr &func_graph) {
  if (func_graph == nullptr) {
    MS_LOG(INFO) << "Func graph is nullptr, skip insert trans op.";
    return false;
  }
  auto mg = func_graph->manager();
  if (mg == nullptr) {
    return false;
  }
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_LOG(INFO) << "Insert TransData for graph. Graph id: " << kernel_graph->graph_id();
  const auto &exe_orders = kernel_graph->execution_order();
  auto size = exe_orders.size();
  for (size_t i = 0; i < size; i++) {
    const auto &new_inputs = TryInsertTransOp(exe_orders[i], func_graph);
    if (!new_inputs.empty()) {
      auto new_node = CreateNewCNode(new_inputs, exe_orders[i], func_graph);
      (void)mg->Replace(exe_orders[i], new_node);
    }
  }

  /**
  const std::vector<AnfNodePtr> &node_lists = TopoSort(graph->get_return());
  for (auto &node : node_lists) {
    if (!AnfAlgo::CheckPrimitiveType(input_node, prim::kPrimTupleGetItem)) {
      continue;
    }
    const auto &all_users = mg->node_users()[node];
    if (all_users.empty()) {
      continue;
    }
    if (std::any_of(all_users.begin(), all_users.end(),
                    [](const AnfNodePtr &u) { return AnfAlgo::CheckPrimitiveType(u, prim::kPrimTransData); })) {
      MS_LOG(INFO) << "The users of TupleGetItem continue TransData, no need insert TransData.";
      continue;
    }
    auto real_node = AnfUtils::VisitKernel(node, 0).first;
    InsertTransDataForOutput(graph, mg, real_node)
  }
   */

  auto out = func_graph->output();
  MS_EXCEPTION_IF_NULL(out);
  if (!out->isa<CNode>()) {
    MS_LOG(INFO) << "Net output is not a cnode, skip insert TransData. " << out->DebugString();
    return true;
  }
  DealOutput(func_graph, mg, out);
  return true;
}
}  // namespace opt
}  // namespace mindspore
