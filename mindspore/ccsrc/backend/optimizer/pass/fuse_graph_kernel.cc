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
#include "backend/optimizer/pass/fuse_graph_kernel.h"

#include <memory>
#include <string>
#include <algorithm>
#include <map>
#include <set>
#include <vector>

#include "base/core_ops.h"
#include "utils/utils.h"
#include "ir/graph_utils.h"
#include "backend/optimizer/common/helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "vm/segment_runner.h"
#include "debug/anf_ir_dump.h"
#include "ir/func_graph_cloner.h"

namespace mindspore {
namespace opt {

const int MAX_GRAPH_KERNEL_OP_FUSION_CAL_STEP_NUM = 5;
const char BiasAddGradOp[] = "BiasAddGrad";

void FuseGraphKernel::Init() {
  // init fuse basic ops
  fusable_basic_ops_ = {prim::kPrimAddN,    prim::kPrimTensorAdd, prim::kPrimMul,        prim::kPrimSub,
                        prim::kPrimMaximum, prim::kPrimMinimum,   prim::kPrimNeg,        prim::kPrimRealDiv,
                        prim::kPrimPow,     prim::kPrimSqrt,      prim::kPrimReciprocal, prim::kPrimExpandDims};
  if (fuse_phase_ == kFusePhaseAfterKernelSelect) {
    fusable_basic_ops_.push_back(prim::kPrimCast);
  }

  // init fuse blacklist graph kernel op
  graph_kernel_black_list_ = {"BNTrainingUpdateSum", "ApplyMomentum", "LayerNormForward", "LambNextMV",
                              "LambUpdateWithLR"};
}

bool FuseGraphKernel::IsGraphKernelFuseGraphKernel(const FuseGraphKernelInfo *cur_graph_kernel_info) {
  if (graph_kernel_info_->GetGraphKernelFusionType() == kernel::FusionType::CONVLUTION ||
      cur_graph_kernel_info->GetGraphKernelFusionType() == kernel::FusionType::CONVLUTION) {
    return false;
  }

  if (graph_kernel_info_->GetGraphKernelFusionType() >= kernel::FusionType::COMMREDUCE &&
      cur_graph_kernel_info->GetGraphKernelFusionType() >= kernel::FusionType::COMMREDUCE) {
    return false;
  }

  // after fuse, the cal step is more than MAX_COMPOSITE_OP_FUSION_CAL_STEP not fuse
  if (graph_kernel_info_->GetCalStepNum() + cur_graph_kernel_info->GetCalStepNum() >
      MAX_GRAPH_KERNEL_OP_FUSION_CAL_STEP_NUM) {
    return false;
  }

  return true;
}

bool FuseGraphKernel::IsGraphKernelFuseBasic(const AnfNodePtr &node) {
  if (!IsPrimitiveCNode(node)) {
    return false;
  }

  if (graph_kernel_info_->GetCalStepNum() + 1 > MAX_FUSE_OP_MUM) {
    return false;
  }

  if (graph_kernel_info_->GetGraphKernelFusionType() != kernel::FusionType::ELEMWISE) {
    return false;
  }

  bool is_basic_op = std::any_of(fusable_basic_ops_.begin(), fusable_basic_ops_.end(),
                                 [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
  return is_basic_op;
}

bool FuseGraphKernel::IsFused(const AnfNodePtr &node) {
  // kernel graph fuse kernel graph
  if (AnfAlgo::IsGraphKernel(node)) {
    auto cnode = node->cast<CNodePtr>();
    FuseGraphKernelInfo cur_graph_kernel_info;
    cur_graph_kernel_info.Init(cnode);
    return IsGraphKernelFuseGraphKernel(&cur_graph_kernel_info);
  }
  return IsGraphKernelFuseBasic(node);
}

bool FuseGraphKernel::IsForwardFused(const AnfNodePtr &node) { return IsFused(node); }

bool FuseGraphKernel::IsBackwardFused(const AnfNodePtr &node) { return IsFused(node); }

std::vector<CNodePtr> FuseGraphKernel::GetToDoList() {
  auto &execution_orders = kernel_graph_->execution_order();
  std::vector<CNodePtr> todos;
  for (auto node : execution_orders) {
    if (!AnfAlgo::IsGraphKernel(node) || !kernel_graph_->nodes().contains(node)) {
      continue;
    }

    auto origin_fg = AnfAlgo::GetCNodeFuncGraphPtr(node);
    auto fg_attr = origin_fg->get_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL);
    if (fg_attr != nullptr) {
      auto fg_name = GetValue<std::string>(fg_attr);
      if (graph_kernel_black_list_.count(fg_name) != 0) {
        continue;
      }
    }

    todos.push_back(node);
  }
  return todos;
}

AnfNodePtrList FuseGraphKernel::GetExpandOuts(const AnfNodePtrList &outs) {
  AnfNodePtrList res;
  if (outs.size() <= 1) {
    return outs;
  }

  for (auto out : outs) {
    AnfNodePtrList real_outs;
    if (IsMakeTupleOut(out, &real_outs)) {
      res.insert(res.end(), real_outs.begin(), real_outs.end());
      continue;
    }
    res.push_back(out);
  }
  return res;
}

void FuseGraphKernel::FuseNodes(const std::vector<AnfNodePtr> &fuse_nodes) {
  FuncGraphPtr fg;
  AnfNodePtrList inputs;
  AnfNodePtrList outputs;
  std::tie(fg, inputs, outputs) = compile::TransformSegmentToAnfGraph(fuse_nodes);

  // Remove nest make tuple in outs
  auto expand_out = GetExpandOuts(outputs);
  KernelType kernel_type = KernelType::AKG_KERNEL;
  auto fuse_new_node = CreateNewFuseCNode(kernel_graph_, fg, inputs, expand_out, kernel_type);

  ReplaceNewFuseCNode(kernel_graph_, fuse_new_node, outputs);

  // Inline origin graphkernel
  auto cnodes = fg->GetOrderedCnodes();
  for (const auto &n : cnodes) {
    if (!AnfAlgo::IsGraphKernel(n)) {
      continue;
    }
    auto graph_kernel_g = GetValueNode<FuncGraphPtr>(n->input(0));
    AnfNodePtrList ins;
    ins.insert(ins.end(), n->inputs().begin() + 1, n->inputs().end());
    auto out = InlineClone(graph_kernel_g, fg, ins, n->input(0)->scope());
    mng_->Replace(n, out);
  }

  EliminateMakeTuple(fg);
  // Set graphkernel flag
  std::string fuse_op_name = "";
  for (auto &fuse_node : fuse_nodes) {
    if (IsPrimitiveCNode(fuse_node)) {
      fuse_op_name += AnfAlgo::GetCNodePrimitive(fuse_node)->name() + "_";
    } else {
      auto fuse_cnode = fuse_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(fuse_cnode);
      auto ori_fg = GetValueNode<FuncGraphPtr>(fuse_cnode->input(kAnfPrimitiveIndex));
      MS_EXCEPTION_IF_NULL(ori_fg);
      auto ori_fg_attr = ori_fg->get_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL);
      auto ori_fg_name = GetValue<std::string>(ori_fg_attr);
      fuse_op_name += ori_fg_name + "_";
    }
  }
  fg->set_attr(FUNC_GRAPH_ATTR_GRAPH_KERNEL, MakeValue(fuse_op_name));
}

AnfNodePtrList FuseGraphKernel::EliminateMakeTuple(const FuncGraphPtr &fg) {
  AnfNodePtrList outs;
  auto out_node = fg->output();
  if (IsPrimitiveCNode(out_node, prim::kPrimMakeTuple)) {
    std::vector<AnfNodePtr> output_args;
    auto out_cnode = out_node->cast<CNodePtr>();
    for (auto out : out_cnode->inputs()) {
      if (IsPrimitiveCNode(out, prim::kPrimMakeTuple)) {
        auto inputs = out->cast<CNodePtr>()->inputs();
        for (size_t i = 1; i < inputs.size(); ++i) {
          output_args.push_back(inputs[i]);
        }
      } else {
        output_args.push_back(out);
      }
    }
    if (output_args.size() != out_cnode->inputs().size()) {
      auto new_out = fg->NewCNode(output_args);
      mng_->Replace(out_node, new_out);
    }

    for (size_t i = 1; i < output_args.size(); ++i) {
      outs.push_back(output_args[i]);
    }
    return outs;
  }

  outs.push_back(out_node);
  return outs;
}
}  // namespace opt
}  // namespace mindspore
