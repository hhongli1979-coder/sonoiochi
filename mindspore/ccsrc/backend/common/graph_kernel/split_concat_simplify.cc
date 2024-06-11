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
#include "backend/common/graph_kernel/split_concat_simplify.h"
#include <memory>
#include <utility>
#include <string>
#include <vector>
#include "ops/auto_generate/gen_ops_primitive.h"
#include "ops/sequence_ops.h"
#include "utils/anf_utils.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "backend/common/graph_kernel/core/graph_kernel_callback.h"
#include "kernel/graph_kernel_info.h"

namespace mindspore::graphkernel {
namespace {
bool IsSplitOut(const BaseRef &n) {
  MS_EXCEPTION_IF_NULL(n);
  if (utils::isa<CNodePtr>(n)) {
    auto cnode = utils::cast<CNodePtr>(n);
    if (!IsPrimitiveCNode(cnode, prim::kPrimTupleGetItem)) {
      return false;
    }
    auto input_node = cnode->input(kRealInputNodeIndexInTupleGetItem);
    return IsPrimitiveCNode(input_node, prim::kPrimSplit);
  }
  return false;
}

bool IsC(const BaseRef &n) {
  MS_EXCEPTION_IF_NULL(n);
  if (utils::isa<AnfNodePtr>(n)) {
    auto in = utils::cast<AnfNodePtr>(n);
    MS_EXCEPTION_IF_NULL(in);
    return in->isa<ValueNode>();
  }
  return false;
}

std::pair<bool, int64_t> GetIntValue(const AnfNodePtr &node) {
  if (node != nullptr && IsValueNode<Int64Imm>(node)) {
    auto value = AnfUtils::GetIntValue(node);
    return std::make_pair(true, value);
  }
  return std::make_pair(false, 0);
}
}  // namespace

AnfNodePtr SplitConcatSimplify::NewReshapeNode(const FuncGraphPtr &func_graph, const CNodePtr &concat_node,
                                               const CNodePtr &split_node, const ShapeVector &shape) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(concat_node);
  MS_EXCEPTION_IF_NULL(split_node);
  auto shape_node = opt::CreateValueNodeWithKernelInfo(func_graph, MakeValue(shape));
  auto res = func_graph->NewCNode(
    {NewValueNode(std::make_shared<Primitive>(prim::kPrimReshape->name())), split_node->input(1), shape_node});
  res->set_abstract(concat_node->abstract()->Clone());
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  if (cb->IsUseDeviceInfo()) {
    // set build info for reshape node
    auto kernel_info_setter = GraphKernelInfoManager::Instance().GetGraphKernelInfo(cb->GetTargetFromContext());
    MS_EXCEPTION_IF_NULL(kernel_info_setter);
    kernel_info_setter->SetKernelInfo(res, KernelType::UNKNOWN_KERNEL_TYPE);
  }
  return res;
}

const BaseRef SplitConcatSimplify::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>(IsSplitOut);
  VarPtr C = std::make_shared<CondVar>(IsC);
  return VectorRef({prim::kPrimConcat, Xs, C});
}

const AnfNodePtr SplitConcatSimplify::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                              const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(node);
  auto scope = node->fullname_with_scope();
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto sz = cnode->inputs().size();
  if (sz == 0) {
    return nullptr;
  }
  auto axis_idx = sz - 1;
  AnfNodePtr axis_node = cnode->input(axis_idx);
  auto [success, concat_axis] = GetIntValue(axis_node);
  if (!success) {
    return nullptr;
  }
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  auto out_shape = cb->GetOutputShape(node, 0);
  if (IsDynamicRank(out_shape) ||
      std::count_if(out_shape.begin(), out_shape.end(), [](int64_t sh) { return sh < 0; }) > 1) {
    return nullptr;
  }
  // check if concat axis is the outermost axis(ignore leading one)
  concat_axis = concat_axis < 0 ? concat_axis + SizeToLong(out_shape.size()) : concat_axis;
  for (size_t i = 0; i < LongToSize(concat_axis); ++i) {
    if (out_shape[i] != 1) {
      MS_LOG(DEBUG) << "node [" << scope << "] can not be simplified, because concat axis is '" << concat_axis
                    << "', output shape is: " << out_shape;
      return nullptr;
    }
  }
  // check if input of concat come from a same Split node
  AnfNodePtr split_node = nullptr;
  for (size_t i = 1; i < axis_idx; ++i) {
    auto get_item = cnode->input(i);
    auto get_item_cnode = get_item->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(get_item_cnode);
    auto split = get_item_cnode->input(kRealInputNodeIndexInTupleGetItem);
    if (split_node == nullptr) {
      split_node = split;
    }
    if (split != split_node) {
      MS_LOG(DEBUG) << "node [" << scope << "] can not be simplified, because concat inputs not come form same Split";
      return nullptr;
    }
    auto [suc, item_idx] = GetIntValue(get_item_cnode->input(kInputNodeOutputIndexInTupleGetItem));
    if (!suc || LongToSize(item_idx) + 1 != i) {
      MS_LOG(DEBUG) << "node [" << scope << "] can not be simplified, because concat inputs are not continuous";
      return nullptr;
    }
  }
  MS_EXCEPTION_IF_NULL(split_node);
  auto split_cnode = split_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(split_cnode);
  auto split_output_num = AnfUtils::GetOutputTensorNum(split_node);
  if (split_output_num + 1 == axis_idx) {
    // all outputs of Split are used by Concat
    MS_LOG(DEBUG) << "node [" << scope << "] can be simplified";
    return NewReshapeNode(func_graph, cnode, split_cnode, out_shape);
  }
  return nullptr;
}
}  // namespace mindspore::graphkernel
