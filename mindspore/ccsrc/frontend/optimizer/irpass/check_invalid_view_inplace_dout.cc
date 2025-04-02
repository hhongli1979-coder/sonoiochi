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
#include <algorithm>
#include <vector>

#include "frontend/optimizer/irpass/check_invalid_view_inplace_dout.h"
#include "include/common/utils/utils.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "pynative/grad/variable.h"
#include "mindspore/core/include/base/base_ref.h"
#include "mindspore/core/include/ir/func_graph_cloner.h"
#include "mindspore/core/include/ir/anf.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ccsrc/pipeline/jit/ps/pass.h"

namespace mindspore {
namespace opt {
namespace irpass {

constexpr auto InvalidInplaceDout = "Invalid_inplace_dout";

namespace {
bool ArgNeedGrad(const BaseRef &arg) {
  if (!utils::isa<tensor::Tensor>(arg)) {
    return false;
  }
  const auto &tensor = utils::cast<tensor::TensorPtr>(arg);
  bool need_grad =
    (tensor->auto_grad_meta_data() != nullptr && tensor->auto_grad_meta_data()->UnsafeGetVariableImpl() != nullptr &&
     tensor->auto_grad_meta_data()->UnsafeGetVariableImpl()->is_need_grad()) ||
    (tensor->param_info() != nullptr && tensor->param_info()->requires_grad());
  return need_grad;
}

bool IsCreatedByViewOp(const AnfNodePtr &node) {
  if (node->isa<CNode>()) {
    auto cnode = node->cast_ptr<CNode>();
    auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
    if (prim != nullptr && prim->graph_view_prim()) {
      return true;
    }
  }
  auto abstract = node->abstract();
  if (abstract != nullptr && abstract->isa<abstract::AbstractRefTensor>()) {
    if (abstract->cast_ptr<abstract::AbstractRefTensor>()->is_view()) {
      return true;
    }
  }
  return false;
}

std::vector<std::size_t> NeedCheckInplaceCNode(const CNodePtr &primal_cnode, const FuncGraphPtr &bprop_fg) {
  MS_EXCEPTION_IF_NULL(primal_cnode);
  const auto &prim = GetCNodePrimitive(primal_cnode);
  // InplaceOp(inplace_changed_input0, ... , unchanged_input0, ...)
  if (prim == nullptr || !prim->inplace_prim()) {
    return {};
  }
  const auto &inputs = primal_cnode->inputs();
  const auto &rw_write_index = prim->rw_write_input_indexes();
  bool exist_view_inplace = std::any_of(rw_write_index.begin(), rw_write_index.end(), [&inputs](const size_t &index) {
    return IsCreatedByViewOp(inputs[index + 1]);
  });
  if (!exist_view_inplace) {
    return {};
  }
  std::vector<std::size_t> result;
  for (size_t input_index = 1; input_index < inputs.size(); ++input_index) {
    const auto &input_abs = inputs[input_index]->abstract();
    if (input_abs != nullptr &&
        (input_abs->isa<abstract::AbstractScalar>() || input_abs->isa<abstract::AbstractMonad>())) {
      continue;
    }
    bool is_need_check_index =
      std::any_of(rw_write_index.begin(), rw_write_index.end(),
                  [&input_index](const size_t &rw_index) { return rw_index == input_index - 1; });
    if (!is_need_check_index) {
      (void)result.emplace_back(input_index);
      MS_LOG(DEBUG) << "Mark inplace primitive's " << input_index << " input as invalid differentiation target.";
    }
  }
  bprop_fg->set_attr(InvalidInplaceDout, MakeValue(result));
  return result;
}

std::vector<bool> GetNeedGradIndex(const VectorRef &args) {
  std::vector<bool> need_grad;
  std::transform(args.begin(), args.end(), std::back_inserter(need_grad),
                 [](const auto &arg) { return ArgNeedGrad(arg); });
  return need_grad;
}

void ResetUselessFuncGraph(const FuncGraphPtr &func_graph, const std::vector<bool> &use_flag) {
  auto bprop_output = func_graph->output();
  MS_LOG(INFO) << "Reset useless element for bprop_output: " << bprop_output->DebugString();
  if (!IsPrimitiveCNode(bprop_output, prim::kPrimMakeTuple)) {
    return;
  }
  auto bprop_cnode = bprop_output->cast<CNodePtr>();
  auto cnode_inputs = bprop_cnode->inputs();
  for (size_t i = 1; i < cnode_inputs.size(); ++i) {
    if (!use_flag[i - 1]) {
      bprop_cnode->set_input(i, NewValueNode(MakeValue<int64_t>(0)));
      MS_LOG(INFO) << "Set bprop cnode's input: " << i << " , as constant zero.";
    }
  }
}

// void ReMarkElementsUseFlag(const FuncGraphPtr &func_graph) {
//   auto func_graph_output = func_graph->output();
//   auto all_nodes = TopoSort(func_graph_output, SuccDeeperSimple);
//   for (auto node : all_nodes) {
//     if (node == func_graph_output) {
//       continue;
//     }
//     auto cnode = node->cast<CNodePtr>();
//     if (cnode == nullptr || !cnode->abstract()->isa<abstract::AbstractTuple>()) {
//       continue;
//     }
//     SetSequenceElementsUseFlagsRecursively(cnode->abstract(), false);
//   }
//   for (auto node : all_nodes) {
//     if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
//       auto cnode = node->cast<CNodePtr>();
//       auto tuple = cnode->input(kIndex1);
//       auto index_value = GetValueNode<Int64ImmPtr>(cnode->input(kIndex2));
//       size_t index = LongToSize(index_value->value());
//       SetSequenceElementsUseFlags(tuple->abstract(), index, true);
//     } else if (IsPrimitiveCNode(node, prim::kPrimAddN)) {
//       auto cnode = node->cast<CNodePtr>();
//       auto tuple = cnode->input(kIndex1);
//       SetSequenceElementsUseFlagsRecursively(tuple->abstract(), true);
//     }
//   }
// }

// bool EraseUnUsedNode(const FuncGraphPtr &func_graph) {
//   bool is_changed = false;
//   auto all_nodes = TopoSort(func_graph->output(), SuccDeeperSimple);
//   for (auto node : all_nodes) {
//     auto cnode = node->cast<CNodePtr>();
//     if (cnode == nullptr || !IsPrimitiveCNode(cnode, prim::kPrimMakeTuple)) {
//       continue;
//     }
//     auto abstract = cnode->abstract()->cast<abstract::AbstractSequencePtr>();
//     MS_LOG(ERROR) << "Check unused tuple element, CNode: " << cnode->DebugString()
//                   << " , abstract: " << abstract->ToString();
//     MS_LOG(ERROR) << "Seq_node size: " << (*abstract->sequence_nodes()).size();
//     for (auto seq_node : (*abstract->sequence_nodes())) {
//       auto indexes = GetSequenceNodeElementsUseFlags(seq_node.lock());
//       for (size_t i = 0; i < (*indexes).size(); ++i) {
//         if (!(*indexes)[i] && GetValueNode<Int64ImmPtr>(cnode->input(i + 1)) == nullptr) {
//           cnode->set_input(i + 1, NewValueNode(MakeValue<int64_t>(0)));
//           is_changed = true;
//         }
//       }
//     }
//   }
//   return is_changed;
// }


bool CheckInvalidDoutOfBprop(const FuncGraphPtr &func_graph, bool need_throw_exception = true) {
  auto all_nodes = TopoSort(func_graph->output(), SuccDeeperSimple);
  for (auto node : all_nodes) {
    auto sub_fg = GetValueNode<FuncGraphPtr>(node);
    if (sub_fg == nullptr || !sub_fg->has_flag(kFlagNeedCheckViewInplaceDoutBprop)) {
      continue;
    }
    const auto &indexs = GetValue<std::vector<std::size_t>>(sub_fg->get_attr(InvalidInplaceDout));
    auto bprop_output = sub_fg->output();
    MS_EXCEPTION_IF_NULL(bprop_output);
    auto abstract = bprop_output->abstract();
    MS_EXCEPTION_IF_NULL(abstract);
    MS_LOG(DEBUG) << "Bprop sub func_graph output: " << bprop_output->DebugString()
                  << " , abstract: " << abstract->ToString();
    auto seq_node = (*abstract->cast<abstract::AbstractSequencePtr>()->sequence_nodes())[0];
    auto bprop_output_indexes = GetSequenceNodeElementsUseFlags(seq_node.lock());
    if (bprop_output_indexes == nullptr) {
      continue;
    }
    for (auto index : indexs) {
      if ((*bprop_output_indexes)[index]) {
        if (need_throw_exception) {
                  MS_LOG(EXCEPTION)
          << "When performing an in-place operation on an object generated by a view operation, it is currently not "
             "supported to compute gradients for the other inputs of this in-place operator.";
        }
        return true;
      }
    }
    sub_fg->erase_flag(kFlagNeedCheckViewInplaceDoutBprop);
  }
  return false;
}

void ClearFuncGraphCNodeAbstract(const FuncGraphPtr &func_graph) {
  std::vector<AnfNodePtr> nodes = TopoSort(func_graph->get_return(), SuccDeeperSimple);
  for (const auto &node : nodes) {
    if (node == nullptr || node->isa<Parameter>() || node->isa<mindspore::ValueNode>()) {
      continue;
    }
    node->set_abstract(nullptr);
    MS_LOG(DEBUG) << "Abstract of node " << node->DebugString() << " is set to nullptr";
  }
}

void CheckInvalidDoutFromElementsUseFlag(const FuncGraphPtr &func_graph) {
#ifdef ENABLE_DUMP_IR
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->CanDump(kIntroductory)) {
    DumpIR("Check_invalid_dout_" + func_graph->ToString() + ".ir", func_graph);
  }
#endif
  CheckInvalidDoutOfBprop(func_graph);
}
}  // namespace

// For GraphMode and grad under @jit
bool CheckInvalidViewInplaceDout::operator()(const FuncGraphPtr &root, const OptimizerPtr &opt) {
  MS_EXCEPTION_IF_NULL(root);
  // No invalid dout according to element use flag
  if (!CheckInvalidDoutOfBprop(root, false)) {
    return false;
  }
  auto cur_func_graph = BasicClone(root);
  CheckInvalidDoutFromElementsUseFlag(cur_func_graph);
  return false;
}

// For Gradjit situation
void CheckBpropGraphHasInvalidDoutHelper(const FuncGraphPtr &func_graph, const VectorRef &args) {
  MS_EXCEPTION_IF_NULL(func_graph);
  if (!CheckInvalidDoutOfBprop(func_graph, false)) {
    return;
  }
  auto indexes = GetNeedGradIndex(args);
  auto output = func_graph->output()->cast<CNodePtr>();
  DumpIR("before_enter_" + func_graph->ToString() + ".ir", func_graph);
  ResetUselessFuncGraph(func_graph, indexes);
  ClearFuncGraphCNodeAbstract(func_graph);
  auto resource = std::make_shared<pipeline::Resource>();
  resource->set_func_graph(func_graph);
  auto new_manager = resource->manager();
  MS_EXCEPTION_IF_NULL(new_manager);
  new_manager->AddFuncGraph(func_graph);
  auto new_func_graph = CheckInvalidDoutGraphPass(resource);
  // check elements use flag
  CheckInvalidDoutFromElementsUseFlag(new_func_graph);
}

void MarkInvalidInplaceOpDout(const FuncGraphPtr &fprop_graph) {
  bool need_check_dout = false;
  for (const auto &node : TopoSort(fprop_graph->return_node(), SuccDeeperSimple)) {
    // Check fprop graph for each prim
    auto k_fg = GetValueNode<FuncGraphPtr>(node);
    if (k_fg == nullptr) {
      continue;
    }
    // Find primal cnode for this fprop
    const auto &primal_cnode_iter = k_fg->transforms().find("primal_cnode");
    if (primal_cnode_iter == k_fg->transforms().end()) {
      continue;
    }
    const auto &primal_cnode = primal_cnode_iter->second.primal_cnode();
    auto bprop_node = k_fg->output()->cast<CNodePtr>()->input(2);
    auto bprop_fg = GetValueNode<FuncGraphPtr>(bprop_node);
    const auto &check_inputs = NeedCheckInplaceCNode(primal_cnode, bprop_fg);
    if (!check_inputs.empty()) {
      bprop_fg->set_flag(kFlagNeedCheckViewInplaceDoutBprop, true);
      bprop_fg->set_flag(FUNC_GRAPH_FLAG_DEFER_INLINE, true);
      need_check_dout = true;
    }
  }
  if (need_check_dout) {
    MS_LOG(INFO) << "Mark invalid inplace dout for func_graph: " << fprop_graph->ToString();
#ifdef ENABLE_DUMP_IR
    auto context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context);
    if (context->CanDump(kIntroductory)) {
      DumpIR("Mark_invalid_dout_" + fprop_graph->ToString() + ".ir", fprop_graph);
    }
#endif
  }
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
