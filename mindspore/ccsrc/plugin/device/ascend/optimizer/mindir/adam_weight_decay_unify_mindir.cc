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
#include "plugin/device/ascend/optimizer/mindir/adam_weight_decay_unify_mindir.h"
#include "ops/nn_optimizer_ops.h"
#include "ops/math_ops.h"
#include "ops/framework_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kAdamWeightDecayInputNum = 11;
const std::vector<size_t> kdamWeightDecayIndexMapping = {9, 3, 2, 1, 4, 5, 11, 6, 12, 8, 7};

ValueNodePtr CreateValueNode(const FuncGraphPtr &graph, double value) {
  auto tensor = std::make_shared<tensor::Tensor>(value);
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  ValueNodePtr value_node = kernel_graph->NewValueNode(tensor->ToAbstract(), tensor);
  return value_node;
}

AnfNodePtr CreateSubCNode(const FuncGraphPtr &graph, const AnfNodePtr &node1, const AnfNodePtr &node2) {
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(kSubOpName)), node1, node2};
  return CreateNodeBase(graph, new_node_inputs, node2);
}
}  // namespace

const BaseRef AdamWeightDecayUnifyMindIR::DefinePattern() const {
  auto Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimAdamWeightDecay, Xs});
}

const AnfNodePtr AdamWeightDecayUnifyMindIR::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                     const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto input_list = cnode->inputs();
  if (input_list.size() != kAdamWeightDecayInputNum) {
    MS_LOG(EXCEPTION) << "AdamWeightDecay's input size must be " << kAdamWeightDecayInputNum << ", but got "
                      << input_list.size();
  }

  // Create New node
  PrimitivePtr prim = std::make_shared<Primitive>(kAdamApplyOneWithDecayAssignOpName);
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(prim)};

  auto num_one = CreateValueNode(func_graph, 1.0);
  // 1 - beta1
  auto beta1_sub = CreateSubCNode(func_graph, num_one, input_list[kIndex5]);
  input_list.push_back(beta1_sub);
  // 1 - beta2
  auto beta2_sub = CreateSubCNode(func_graph, num_one, input_list[kIndex6]);
  input_list.push_back(beta2_sub);
  for (size_t i = 1; i < input_list.size() - 1; ++i) {
    const auto &cur_node = input_list[kdamWeightDecayIndexMapping[i - 1]];
    (void)new_node_inputs.emplace_back(cur_node);
  }
  auto new_cnode = NewCNode(new_node_inputs, func_graph);
  MS_EXCEPTION_IF_NULL(new_cnode);
  new_cnode->set_scope(node->scope());
  new_cnode->set_abstract(node->abstract());
  return new_cnode;
}

CNodePtr AdamWeightDecaySingleOpUnifyMindIR::CreateAdamApplyOneWeightDecayAssign(const FuncGraphPtr &func_graph,
                                                                                 const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(equiv);
  PrimitivePtr prim = std::make_shared<Primitive>(kAdamApplyOneWithDecayAssignOpName);
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(prim)};
  for (const auto &input_var : input_vars_) {
    auto input_node = utils::cast<AnfNodePtr>((*equiv)[input_var]);
    MS_EXCEPTION_IF_NULL(input_node);
    new_node_inputs.push_back(input_node);
  }
  auto new_node = NewCNode(new_node_inputs, func_graph);
  return new_node;
}

const BaseRef AdamWeightDecaySingleOpUnifyMindIR::DefinePattern() const {
  // beta1 * m
  VectorRef mul0 = VectorRef({prim::kPrimMul, input_vars_[kIndex5], input_vars_[kIndex2]});
  // (1 - beta1) * gradient
  VectorRef mul1 = VectorRef({prim::kPrimMul, input_vars_[kIndex6], input_vars_[kIndex0]});
  // beta1 * m + (1 - beta1) * gradient
  VectorRef add0 = VectorRef({m_var_, mul0, mul1});

  // beta2 * v
  VectorRef mul2 = VectorRef({prim::kPrimMul, input_vars_[kIndex7], input_vars_[kIndex1]});
  // gradient^2
  VectorRef square0 = VectorRef({prim::kPrimSquare, input_vars_[kIndex0]});
  // (1 - beta2) * gradient^2
  VectorRef mul3 = VectorRef({prim::kPrimMul, input_vars_[kIndex8], square0});
  // beta2 * v + (1 - beta2) * gradient^2
  VectorRef add1 = VectorRef({v_var_, mul2, mul3});

  // sqrt(v)
  VectorRef sqrt0 = VectorRef({prim::kPrimSqrt, add1});
  // eps + sqrt(v)
  VectorRef add2 = VectorRef({prim::kPrimAdd, input_vars_[kIndex10], sqrt0});
  // update = m / (eps + sqrt(v))
  VectorRef div0 = VectorRef({prim::kPrimRealDiv, add0, add2});
  // weight_decay * param
  VectorRef mul4 = VectorRef({prim::kPrimMul, input_vars_[kIndex9], input_vars_[kIndex3]});
  // update = weight_decay * param + update
  VectorRef add3 = VectorRef({prim::kPrimAdd, mul4, div0});
  // update = lr * update
  VectorRef mul5 = VectorRef({prim::kPrimMul, input_vars_[kIndex4], add3});
  // param - update
  VectorRef sub0 = VectorRef({param_var_, input_vars_[kIndex3], mul5});

  auto update_state = std::make_shared<Var>();
  // assign param
  VectorRef assign0 = VectorRef({prim::kPrimAssign, input_vars_[kIndex3], sub0, update_state});
  VectorRef depend0 = VectorRef({prim::kPrimDepend, sub0, assign0});
  // assign m
  VectorRef assign1 = VectorRef({prim::kPrimAssign, input_vars_[kIndex2], add0, update_state});
  VectorRef depend1 = VectorRef({prim::kPrimDepend, depend0, assign1});
  // assign v
  VectorRef assign2 = VectorRef({prim::kPrimAssign, input_vars_[kIndex1], add1, update_state});
  return VectorRef({prim::kPrimDepend, depend1, assign2});
}

const AnfNodePtr AdamWeightDecaySingleOpUnifyMindIR::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                             const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  AnfNodePtr new_param = nullptr;
  if (common::AnfAlgo::CheckPrimitiveType(node, prim::kPrimDepend)) {
    auto iter = (*equiv).find(param_var_);
    if (iter == (*equiv).end()) {
      MS_LOG(INTERNAL_EXCEPTION) << "The equiv map is expected to contains the sub0 var after matched."
                                 << trace::DumpSourceLines(node);
    }
    new_param = utils::cast<AnfNodePtr>(iter->second);
  }
  MS_EXCEPTION_IF_NULL(new_param);
  auto new_node = CreateAdamApplyOneWeightDecayAssign(func_graph, equiv);
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_scope(new_param->scope());
  // Set abstract of new node
  AbstractBasePtrList new_node_abstract_list;
  auto iter_m = (*equiv).find(m_var_);
  if (iter_m == (*equiv).end()) {
    MS_LOG(INTERNAL_EXCEPTION) << "The equiv map is expected to contains the var after matched."
                               << trace::DumpSourceLines(node);
  }
  auto iter_v = (*equiv).find(v_var_);
  if (iter_v == (*equiv).cend()) {
    MS_LOG(INTERNAL_EXCEPTION) << "The equiv map is expected to contains the var after matched."
                               << trace::DumpSourceLines(node);
  }
  auto new_m = utils::cast<AnfNodePtr>(iter_m->second);
  MS_EXCEPTION_IF_NULL(new_m);
  auto new_v = utils::cast<AnfNodePtr>(iter_v->second);
  MS_EXCEPTION_IF_NULL(new_v);
  new_node_abstract_list.push_back(new_v->abstract());
  new_node_abstract_list.push_back(new_m->abstract());
  new_node_abstract_list.push_back(new_param->abstract());
  auto abstract_tuple = std::make_shared<abstract::AbstractTuple>(new_node_abstract_list);
  new_node->set_abstract(abstract_tuple);
  // Create tuple_getitem node for outputs
  std::vector<AnfNodePtr> new_node_outputs;
  CreateMultipleOutputsOfAnfNode(func_graph, new_node, kAdamApplyOneOutputNum, &new_node_outputs);
  if (new_node_outputs.size() != kAdamApplyOneOutputNum) {
    MS_LOG(INTERNAL_EXCEPTION) << "The output size of node " << new_node->DebugString() << " should be "
                               << kAdamApplyOneOutputNum << trace::DumpSourceLines(node);
  }
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  (void)manager->Replace(new_v, new_node_outputs[kIndex0]);
  (void)manager->Replace(new_m, new_node_outputs[kIndex1]);
  return new_node_outputs[kIndex2];
}
}  // namespace opt
}  // namespace mindspore
