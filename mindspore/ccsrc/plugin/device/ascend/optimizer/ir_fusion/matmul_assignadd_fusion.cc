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

#include "plugin/device/ascend/optimizer/ir_fusion/matmul_assignadd_fusion.h"
#include <vector>
#include <set>
#include <memory>
#include <utility>
#include <functional>
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMatmulInputSize = 4;
}  // namespace

CNodePtr MatmulAssignAddFusion::GetMatmul(const CNodePtr &assign_add) const {
  AnfNodePtr matmul;
  auto assign_value_input = common::AnfAlgo::GetInputNode(assign_add, 1);
  // value input of AssignAdd should be Matmul or Matmul-Cast
  if (common::AnfAlgo::CheckPrimitiveType(assign_value_input, prim::kPrimMatMul)) {
    matmul = assign_value_input;
  } else if (common::AnfAlgo::CheckPrimitiveType(assign_value_input, prim::kPrimCast)) {
    auto cast_input = common::AnfAlgo::GetInputNode(assign_value_input->cast<CNodePtr>(), 0);
    if (common::AnfAlgo::CheckPrimitiveType(cast_input, prim::kPrimMatMul)) {
      matmul = cast_input;
    } else {
      return nullptr;
    }
  } else {
    return nullptr;
  }
  return matmul->cast<CNodePtr>();
}

bool MatmulAssignAddFusion::SupportFusion(const CNodePtr &assign_add, const CNodePtr &matmul,
                                          const FuncGraphManagerPtr &manager) const {
  // check dtype
  const std::set<TypeId> addmm_support_dtype = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
  auto matmul_dtype = common::AnfAlgo::GetOutputInferDataType(matmul, 0);
  auto assign_add_dtype = common::AnfAlgo::GetOutputInferDataType(assign_add, 0);
  if (addmm_support_dtype.find(matmul_dtype) == addmm_support_dtype.end() ||
      addmm_support_dtype.find(assign_add_dtype) == addmm_support_dtype.end()) {
    MS_LOG(INFO) << "Not support datatype: " << matmul_dtype << "(MatMul datatype) and " << assign_add_dtype
                 << "(AssignAdd datatype), skip fusion.";
    return false;
  }
  // check matmul input number
  if (common::AnfAlgo::GetInputNum(matmul) != kMatmulInputSize) {
    MS_LOG(INFO) << "The input size of " << matmul->fullname_with_scope() << " is not " << kMatmulInputSize
                 << ", skip fusion.";
    return false;
  }
  // check if matmul has other user
  auto &node_users = manager->node_users();
  if (node_users[matmul].size() > 1) {
    MS_LOG(INFO) << "Node" << matmul->fullname_with_scope() << " has other user, skip fusion.";
    return false;
  }

  return true;
}

AnfNodePtr MatmulAssignAddFusion::CreateTranspose(const KernelGraphPtr &kernel_graph, const AnfNodePtr &assign_add,
                                                  const AnfNodePtr &matmul_input) const {
  auto perm_node = kernel_graph->NewValueNode(MakeValue(std::vector<int64_t>{1, 0}));
  std::vector<AnfNodePtr> new_inputs = {NewValueNode(std::make_shared<Primitive>(kTransposeOpName)), matmul_input,
                                        perm_node};
  auto transpose = kernel_graph->NewCNode(new_inputs);
  transpose->set_scope(assign_add->scope());
  auto dtype = common::AnfAlgo::GetOutputInferDataType(matmul_input, 0);
  auto shape = common::AnfAlgo::GetOutputInferShape(matmul_input, 0);
  std::swap(shape[0], shape[1]);
  common::AnfAlgo::SetOutputInferTypeAndShape({dtype}, {shape}, transpose.get());
  return transpose;
}

AnfNodePtr MatmulAssignAddFusion::CreateInplaceAddmm(const KernelGraphPtr &kernel_graph, const CNodePtr &assign_add,
                                                     const CNodePtr &matmul) const {
  // input: {prim, assign_variable, mat_input1, mat_input2, beta(1), alpha(1), monad}
  auto prim = std::make_shared<Primitive>("InplaceAddmm");
  std::vector<AnfNodePtr> new_inputs = {NewValueNode(prim), assign_add->input(kIndex1)};
  auto transpose_a = common::AnfAlgo::GetInputNode(matmul, kIndex2);
  auto transpose_b = common::AnfAlgo::GetInputNode(matmul, kIndex3);
  if (transpose_a->isa<ValueNode>() && GetValue<bool>(transpose_a->cast<ValueNodePtr>()->value())) {
    (void)new_inputs.emplace_back(CreateTranspose(kernel_graph, assign_add, matmul->input(kIndex1)));
  } else {
    (void)new_inputs.emplace_back(matmul->input(1));
  }
  if (transpose_b->isa<ValueNode>() && GetValue<bool>(transpose_b->cast<ValueNodePtr>()->value())) {
    (void)new_inputs.emplace_back(CreateTranspose(kernel_graph, assign_add, matmul->input(kIndex2)));
  } else {
    (void)new_inputs.emplace_back(matmul->input(2));
  }
  (void)new_inputs.emplace_back(kernel_graph->NewValueNode(MakeValue(int64_t(1))));
  (void)new_inputs.emplace_back(kernel_graph->NewValueNode(MakeValue(int64_t(1))));
  // add monad if have
  for (size_t idx = kIndex3; idx < assign_add->size(); ++idx) {
    (void)new_inputs.emplace_back(assign_add->input(idx));
  }

  auto inplace_addmm = kernel_graph->NewCNode(new_inputs);
  inplace_addmm->set_scope(assign_add->scope());
  inplace_addmm->set_abstract(assign_add->abstract());
  return inplace_addmm;
}

const BaseRef MatmulAssignAddFusion::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimAssignAdd, Xs});
}

const AnfNodePtr MatmulAssignAddFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto assign_add = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(assign_add);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  CNodePtr matmul = GetMatmul(assign_add);
  if (matmul == nullptr) {
    return nullptr;
  }
  if (!SupportFusion(assign_add, matmul, manager)) {
    return nullptr;
  }

  return CreateInplaceAddmm(kernel_graph, assign_add, matmul);
}
}  // namespace opt
}  // namespace mindspore
