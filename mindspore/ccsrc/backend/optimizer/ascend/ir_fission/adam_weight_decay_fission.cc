/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "backend/optimizer/ascend/ir_fission/adam_weight_decay_fission.h"
#include <memory>
#include <vector>
#include <string>
#include "backend/session/anf_runtime_algorithm.h"
#include "base/core_ops.h"

namespace mindspore {
namespace opt {
namespace {
// AdamWeightDecay's inputs: param, m, v, lr, beta1, beta2, eps, weight_decay, gradient
enum AdamWeightDecayInput {
  kPrimName,
  kIdxParam,
  kIdxM,
  kIdxV,
  kIdxLr,
  kIdxBeta1,
  kIdxBeta2,
  kIdxEps,
  kIdxWeightDecay,
  kIdxGradient,
  kAamWeightDecayInputNum = kIdxGradient
};

AnfNodePtr CreateNodeOfBinaryOp(const FuncGraphPtr &graph, const string &op_name, const AnfNodePtr &node1,
                                const AnfNodePtr &node2) {
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(op_name)), node1, node2};
  auto new_node = graph->NewCNode(new_node_inputs);
  MS_EXCEPTION_IF_NULL(new_node);

  new_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  new_node->set_scope(node1->scope());
  new_node->set_abstract(node1->abstract());

  auto types = {AnfAlgo::GetOutputInferDataType(node2, 0)};
  auto shapes = {AnfAlgo::GetOutputInferShape(node2, 0)};
  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, new_node.get());

  return new_node;
}

AnfNodePtr CreateNodeOfUnaryOp(const FuncGraphPtr &graph, const string &op_name, const AnfNodePtr &node) {
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(op_name)), node};
  auto new_node = graph->NewCNode(new_node_inputs);
  MS_EXCEPTION_IF_NULL(new_node);

  new_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  new_node->set_scope(node->scope());
  new_node->set_abstract(node->abstract());

  auto types = {AnfAlgo::GetOutputInferDataType(node, 0)};
  auto shapes = {AnfAlgo::GetOutputInferShape(node, 0)};
  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, new_node.get());

  return new_node;
}
}  // namespace

const BaseRef AdamWeightDecayFission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimAdamWeightDecay, Xs});
}

const AnfNodePtr AdamWeightDecayFission::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                 const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto adam_weight_decay_cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(adam_weight_decay_cnode);
  CheckCNodeInputSize(adam_weight_decay_cnode, kAamWeightDecayInputNum);
  const auto ori_inputs = adam_weight_decay_cnode->inputs();

  // create beta1 * m
  auto mul_1 = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxBeta1], ori_inputs[kIdxM]);
  // create beta1 * gradient
  auto mul_2 = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxBeta1], ori_inputs[kIdxGradient]);
  // create gradient - beta1 * gradient = (1 - beat1) * gradient
  auto sub_1 = CreateNodeOfBinaryOp(graph, kSubOpName, ori_inputs[kIdxGradient], mul_2);
  // create next_m = beta1 * m + (1 - beat1) * gradient
  auto add_1 = CreateNodeOfBinaryOp(graph, kTensorAddOpName, mul_1, sub_1);

  // create beta2 * v
  auto mul_3 = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxBeta2], ori_inputs[kIdxV]);
  // create gradient^2
  auto square = CreateNodeOfUnaryOp(graph, kSquareOpName, ori_inputs[kIdxGradient]);
  // create beta2 * gradient^2
  auto mul_4 = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxBeta2], square);
  // create (1 - beta2) * gradient^2 = gradient^2 - beta2 * gradient^2
  auto sub_2 = CreateNodeOfBinaryOp(graph, kSubOpName, square, mul_4);
  // create next_v = beta2 * v + (1 - beta2) * gradient^2
  auto add_2 = CreateNodeOfBinaryOp(graph, kTensorAddOpName, mul_3, sub_2);

  // create sqrt(next_v)
  auto sqrt = CreateNodeOfUnaryOp(graph, kSqrtOpName, add_2);
  // create eps + sqrt(next_v)
  auto add_3 = CreateNodeOfBinaryOp(graph, kTensorAddOpName, ori_inputs[kIdxEps], sqrt);
  // create update = next_m / (eps + sqrt(next_v))
  auto real_div = CreateNodeOfBinaryOp(graph, kRealDivOpName, add_1, add_3);
  // create weight_decay * param
  auto mul_5 = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxWeightDecay], ori_inputs[kIdxParam]);
  // create update <== weight_decay * param + update
  auto add_4 = CreateNodeOfBinaryOp(graph, kTensorAddOpName, mul_5, real_div);
  // create update_with_lr = lr * update
  auto mul_6 = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxLr], add_4);
  // create param - update_with_lr
  auto sub_3 = CreateNodeOfBinaryOp(graph, kSubOpName, ori_inputs[kIdxParam], mul_6);

  // create param = param - update_with_lr
  auto assign_1 = CreateNodeOfBinaryOp(graph, prim::kPrimAssign->name(), ori_inputs[kIdxParam], sub_3);
  // create m = next_m
  auto assign_2 = CreateNodeOfBinaryOp(graph, prim::kPrimAssign->name(), ori_inputs[kIdxM], add_1);
  // create v = next_v
  auto assign_3 = CreateNodeOfBinaryOp(graph, prim::kPrimAssign->name(), ori_inputs[kIdxV], add_2);

  auto depend_1 = CreateNodeOfBinaryOp(graph, prim::kPrimDepend->name(), sub_3, assign_1);
  auto depend_2 = CreateNodeOfBinaryOp(graph, prim::kPrimDepend->name(), depend_1, assign_2);
  auto depend_3 = CreateNodeOfBinaryOp(graph, prim::kPrimDepend->name(), depend_2, assign_3);

  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), depend_1, depend_2, depend_3};
  auto make_tuple = graph->NewCNode(make_tuple_inputs);
  MS_EXCEPTION_IF_NULL(make_tuple);
  return make_tuple;
}
}  // namespace opt
}  // namespace mindspore
