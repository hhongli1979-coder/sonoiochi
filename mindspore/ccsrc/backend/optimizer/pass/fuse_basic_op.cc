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
#include "backend/optimizer/pass/fuse_basic_op.h"

#include <memory>
#include <string>
#include <algorithm>
#include <unordered_set>
#include <map>
#include <unordered_map>
#include <set>
#include <vector>

#include "base/core_ops.h"
#include "ir/graph_utils.h"
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "vm/segment_runner.h"
#include "debug/anf_ir_dump.h"
#include "ir/func_graph_cloner.h"
#include "backend/kernel_compiler/oplib/oplib.h"
#include "backend/kernel_compiler/tbe/tbe_convert_utils.h"

namespace mindspore {
namespace opt {
void FuseBasicOp::Init() {
  // init fuse basic ops
  fusable_basic_ops_ = {prim::kPrimTensorAdd, prim::kPrimMul, prim::kPrimSub};
  if (fuse_phase_ == kFusePhaseAfterKernelSelect) {
    fusable_basic_ops_.push_back(prim::kPrimCast);
  }
}

std::vector<CNodePtr> FuseBasicOp::GetToDoList() {
  auto &execution_orders = kernel_graph_->execution_order();
  std::vector<CNodePtr> todos;
  for (auto node : execution_orders) {
    bool is_basic_op = std::any_of(fusable_basic_ops_.begin(), fusable_basic_ops_.end(),
                                   [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
    if (is_basic_op && kernel_graph_->nodes().contains(node)) {
      todos.push_back(node);
    }
  }
  std::reverse(todos.begin(), todos.end());
  return todos;
}

bool FuseBasicOp::IsFuseMutiOut(const AnfNodePtr &node) {
  auto &users = mng_->node_users()[node];
  int user_count = users.size();
  if (user_count > 1) {
    auto &fuse_nodes = graph_kernel_info_->GetFuseNodes();
    std::set<AnfNodePtr> fused_nodes_set(fuse_nodes.begin(), fuse_nodes.end());
    for (auto &user : users) {
      auto user_node = user.first;
      auto user_cnode = user_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(user_cnode);
      if ((IsPrimitiveCNode(user_cnode, prim::kPrimDepend) || IsPrimitiveCNode(user_cnode, prim::kPrimControlDepend) ||
           IsPrimitiveCNode(user_cnode, prim::kPrimMakeTuple)) &&
          user_cnode->size() == 1) {
        user_count--;
        continue;
      }
      if (fused_nodes_set.count(user_node) != 0) {
        user_count--;
      }
    }

    if (user_count > 1) {
      return true;
    }
  }
  return false;
}

bool FuseBasicOp::IsForwardFused(const AnfNodePtr &node) {
  if (!IsPrimitiveCNode(node)) {
    return false;
  }

  if (graph_kernel_info_->GetCalStepNum() + 1 >= MAX_FUSE_OP_MUM) {
    return false;
  }

  bool is_basic_op = std::any_of(fusable_basic_ops_.begin(), fusable_basic_ops_.end(),
                                 [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });

  if (!is_basic_op) {
    return false;
  }
  // do not generate muti out
  if (IsFuseMutiOut(node)) {
    return false;
  }

  // Transdata + cast
  if (IsPrimitiveCNode(node, prim::KPrimTransData)) {
    if (IsPrimitiveCNode(fuse_cnode_, prim::kPrimCast) && graph_kernel_info_->GetFuseNodes().size() == 1) {
      return true;
    }
    return false;
  }

  auto op_info_ptr = kernel::OpLib::FindOp(AnfAlgo::GetCNodePrimitive(node)->name(), kernel::kAKG);
  if (op_info_ptr == nullptr) {
    return false;
  }

  // reduce not fuse reduce
  if (graph_kernel_info_->GetGraphKernelFusionType() == kernel::FusionType::COMMREDUCE &&
      GetFusionType(op_info_ptr->fusion_type()) == kernel::FusionType::COMMREDUCE) {
    return false;
  }
  return true;
}

bool FuseBasicOp::IsBackwardFused(const AnfNodePtr &node) { return false; }

void FuseBasicOp::FuseNodes(const std::vector<AnfNodePtr> &fuse_nodes) {
  FuncGraphPtr fg;
  AnfNodePtrList inputs;
  AnfNodePtrList outputs;
  std::tie(fg, inputs, outputs) = compile::TransformSegmentToAnfGraph(fuse_nodes);
  RemoveControlDependOut(fg, &outputs, mng_);
  auto kernel_type = KernelType::AKG_KERNEL;
  auto fuse_new_node = CreateNewFuseCNode(kernel_graph_, fg, inputs, outputs, kernel_type);

  ReplaceNewFuseCNode(kernel_graph_, fuse_new_node, outputs);

  // Set graph kernel attr
  std::string fuse_op_name = "";
  for (auto &fuse_node : fuse_nodes) {
    fuse_op_name += AnfAlgo::GetCNodePrimitive(fuse_node)->name() + "_";
  }
  fg->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue(fuse_op_name));
}

void FuseBasicOp::SearchForDependNode(const AnfNodeSet &outputs_set, const AnfNodeIndexSet &users,
                                      std::vector<CNodePtr> *control_depend_nodes,
                                      std::vector<size_t> *control_depend_use_index, bool *is_only_control_depend_use,
                                      AnfNodePtr *use_out) {
  for (auto &user : users) {
    auto use_node = user.first;
    if (outputs_set.count(use_node) == 0 && !(IsPrimitiveCNode(use_node, prim::kPrimControlDepend))) {
      *is_only_control_depend_use = false;
      continue;
    }
    if (outputs_set.count(use_node) != 0) {
      *use_out = use_node;
    }
    if (IsPrimitiveCNode(use_node, prim::kPrimControlDepend)) {
      control_depend_nodes->push_back(use_node->cast<CNodePtr>());
      control_depend_use_index->push_back(user.second);
    }
  }
}

bool FuseBasicOp::FindControlDependOut(AnfNodePtrList *outputs, const AnfNodePtrList &vir_outputs,
                                       const FuncGraphManagerPtr &mng,
                                       std::unordered_map<AnfNodePtr, AnfNodePtr> *eqv) {
  AnfNodeSet outputs_set;
  for (auto out : *outputs) {
    outputs_set.insert(out);
  }
  bool has_erase_outs = false;
  size_t index = -1;
  for (auto it = outputs->begin(); it != outputs->end();) {
    index++;
    auto out = *it;
    (*eqv)[out] = vir_outputs[index];
    auto users = mng->node_users()[out];
    bool is_only_control_depend_use = true;
    std::vector<size_t> control_depend_use_index;
    std::vector<CNodePtr> control_depend_nodes;
    AnfNodePtr use_out = nullptr;
    SearchForDependNode(outputs_set, users, &control_depend_nodes, &control_depend_use_index,
                        &is_only_control_depend_use, &use_out);
    if (is_only_control_depend_use && !control_depend_nodes.empty()) {
      MS_EXCEPTION_IF_NULL(use_out);
      it = outputs->erase(it);
      for (size_t i = 0; i < control_depend_nodes.size(); ++i) {
        auto control_depend_node = control_depend_nodes[i];
        std::vector<AnfNodePtr> new_control_depend_inputs;
        for (size_t j = 0; j < control_depend_node->size(); ++j) {
          if (j == control_depend_use_index[i]) {
            new_control_depend_inputs.push_back(use_out);
          } else {
            new_control_depend_inputs.push_back(control_depend_node->input(j));
          }
        }
        auto new_control_depend = control_depend_node->func_graph()->NewCNode(new_control_depend_inputs);
        mng->Replace(control_depend_node, new_control_depend);
        has_erase_outs = true;
      }
    } else {
      it++;
    }
  }
  return has_erase_outs;
}

void FuseBasicOp::RemoveControlDependOut(const FuncGraphPtr &fg, AnfNodePtrList *outputs,
                                         const FuncGraphManagerPtr &mng) {
  AnfNodePtrList vir_outputs;
  std::unordered_map<AnfNodePtr, AnfNodePtr> eqv;
  auto fg_outputs = fg->output();
  if (IsPrimitiveCNode(fg_outputs, prim::kPrimMakeTuple)) {
    auto cnode = fg_outputs->cast<CNodePtr>();
    for (size_t i = 1; i < cnode->size(); ++i) {
      vir_outputs.push_back(cnode->input(i));
    }
  } else {
    vir_outputs.push_back(fg_outputs);
  }

  if (vir_outputs.size() != outputs->size()) {
    MS_LOG(EXCEPTION) << "The size of virtual output of the fg is not the same with the real output";
  }

  if (!FindControlDependOut(outputs, vir_outputs, mng, &eqv)) {
    return;
  }

  AnfNodePtr fg_new_output;
  if (outputs->size() > 1) {
    std::vector<AnfNodePtr> output_args;
    output_args.push_back(NewValueNode(prim::kPrimMakeTuple));
    (void)std::transform(std::begin(*outputs), std::end(*outputs), std::back_inserter(output_args),
                         [&eqv](const AnfNodePtr &o) -> AnfNodePtr { return eqv[o]; });
    // Set output for AnfGraph
    fg_new_output = fg->NewCNode(output_args);
  } else {
    fg_new_output = eqv[(*outputs)[0]];
  }
  fg->set_output(fg_new_output, true);
}
}  // namespace opt
}  // namespace mindspore
