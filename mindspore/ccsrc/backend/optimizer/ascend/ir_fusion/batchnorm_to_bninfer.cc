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
#include "backend/optimizer/ascend/ir_fusion/batchnorm_to_bninfer.h"
#include <memory>
#include <vector>
#include "backend/session/anf_runtime_algorithm.h"
#include "ir/primitive.h"
#include "utils/utils.h"
#include "frontend/operator/ops.h"
#include "abstract/abstract_value.h"
#include "backend/optimizer/common/helper.h"

namespace mindspore {
namespace opt {
namespace {
CNodePtr CreateBNInfer(const FuncGraphPtr &graph, const CNodePtr &batchnorm, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(batchnorm);
  MS_EXCEPTION_IF_NULL(node);
  std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(kBNInferOpName))};
  for (size_t i = 1; i < batchnorm->size(); ++i) {
    inputs.push_back(batchnorm->input(i));
  }
  auto new_node = graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_scope(batchnorm->scope());
  new_node->set_abstract(node->abstract());
  AnfAlgo::CopyNodeAttr(kAttrEpsilon, batchnorm, new_node);
  return new_node;
}

CNodePtr CreateBNInference(const FuncGraphPtr &graph, const CNodePtr &batchnorm, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(batchnorm);
  MS_EXCEPTION_IF_NULL(node);
  std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(kBNInferenceOpName))};
  inputs.push_back(batchnorm->input(1));
  inputs.push_back(batchnorm->input(4));
  inputs.push_back(batchnorm->input(5));
  inputs.push_back(batchnorm->input(2));
  inputs.push_back(batchnorm->input(3));
  auto new_node = graph->NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_scope(batchnorm->scope());
  new_node->set_abstract(node->abstract());
  AnfAlgo::CopyNodeAttr(kAttrEpsilon, batchnorm, new_node);
  AnfAlgo::SetNodeAttr(kAttrMode, MakeValue<int>(1), new_node);
  AnfAlgo::SetNodeAttr(kAttrUseGlobalStats, MakeValue<bool>(true), new_node);
  AnfAlgo::SetNodeAttr(kAttrMomentum, MakeValue<float>(1), new_node);
  return new_node;
}

bool CheckIndex(const AnfNodePtr &index_node) {
  MS_EXCEPTION_IF_NULL(index_node);
  if (!IsValueNode<Int32Imm>(index_node)) {
    return false;
  }
  ValueNodePtr value_node = index_node->cast<ValueNodePtr>();
  MS_EXCEPTION_IF_NULL(value_node);
  int index = GetValue<int>(value_node->value());
  if (index != 0) {
    MS_LOG(DEBUG) << "tuple_getitem must be 0th output of BatchNorm";
    return false;
  }
  return true;
}

bool CheckBatchNorm(const FuncGraphPtr &graph, const CNodePtr &batchnorm) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(batchnorm);
  if (batchnorm->size() < kBatchNormInputNum + 1) {
    MS_LOG(DEBUG) << "BatchNorm's input less than " << kBatchNormInputNum;
    return false;
  }
  if (!AnfAlgo::HasNodeAttr(kAttrIsTraining, batchnorm)) {
    return false;
  }
  auto is_training = AnfAlgo::GetNodeAttr<bool>(batchnorm, kAttrIsTraining);
  if (is_training) {
    MS_LOG(DEBUG) << "is_training is true, no need do fusion";
    return false;
  }

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  for (const auto &node_index : manager->node_users()[batchnorm]) {
    AnfNodePtr output = node_index.first;
    MS_EXCEPTION_IF_NULL(output);
    if (!IsPrimitiveCNode(output, prim::kPrimTupleGetItem)) {
      continue;
    }
    size_t index = AnfAlgo::GetTupleGetItemOutIndex(output->cast<CNodePtr>());
    if (index != 0) {
      return false;
    }
  }
  return true;
}

bool NeedFusion(const FuncGraphPtr &graph, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto tuple_getitem = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(tuple_getitem);
  CheckCNodeInputSize(tuple_getitem, kTupleGetItemInputSize);
  AnfNodePtr index_node = tuple_getitem->input(kInputNodeOutputIndexInTupleGetItem);
  MS_EXCEPTION_IF_NULL(index_node);
  if (!CheckIndex(index_node)) {
    return false;
  }

  AnfNodePtr batchnorm_anf = tuple_getitem->input(kRealInputNodeIndexInTupleGetItem);
  MS_EXCEPTION_IF_NULL(batchnorm_anf);
  if (!batchnorm_anf->isa<CNode>()) {
    return false;
  }
  return CheckBatchNorm(graph, batchnorm_anf->cast<CNodePtr>());
}

// Check the back 4 inputs of batchnorm are all value nodes
bool HasFourConstantInputs(const CNodePtr &batchnorm) {
  MS_EXCEPTION_IF_NULL(batchnorm);
  int count = 0;
  for (size_t i = 2; i < batchnorm->size(); ++i) {
    auto input = batchnorm->input(i);
    MS_EXCEPTION_IF_NULL(input);
    if (!input->isa<ValueNode>()) {
      return false;
    }
    count++;
  }
  return count == 4;
}

}  // namespace

const BaseRef BatchNorm2BNInfer::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  VarPtr Y = std::make_shared<Var>();
  MS_EXCEPTION_IF_NULL(Xs);
  MS_EXCEPTION_IF_NULL(Y);
  VectorRef batchnorm({batch_norm_var_, Xs});
  VectorRef pattern({prim::kPrimTupleGetItem, batchnorm, Y});
  return pattern;
}

const AnfNodePtr BatchNorm2BNInfer::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                            const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(equiv);
  if (!NeedFusion(graph, node)) {
    MS_LOG(INFO) << "Don't meet the condition, quit fusion";
    return nullptr;
  }
  AnfNodePtr batchnorm_anf = GetAnfNodeByVar(equiv, batch_norm_var_);
  if (!batchnorm_anf->isa<CNode>()) {
    MS_LOG(INFO) << "batchnorm_anf is not a CNode";
    return nullptr;
  }
  auto batchnorm = batchnorm_anf->cast<CNodePtr>();
  if (!HasFourConstantInputs(batchnorm)) {
    return CreateBNInfer(graph, batchnorm, node);
  }
  return CreateBNInference(graph, batchnorm, node);
}
}  // namespace opt
}  // namespace mindspore
