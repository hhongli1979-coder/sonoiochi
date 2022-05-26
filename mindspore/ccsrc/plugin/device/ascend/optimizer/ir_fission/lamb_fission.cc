/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "plugin/device/ascend/optimizer/ir_fission/lamb_fission.h"
#include <memory>
#include <vector>
#include <string>
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ops/core_ops.h"
#include "backend/common/optimizer/optimizer.h"

namespace mindspore {
namespace opt {
namespace {
// Lamb's inputs: param, m, v, lr, beta1, beta2, eps, weight_decay, global_step, gradient
constexpr size_t kParamIndex = 1;
constexpr size_t kMIndex = 2;
constexpr size_t kVIndex = 3;
constexpr size_t kLearningRateIndex = 4;
constexpr size_t kBeta1Index = 5;
constexpr size_t kBeta2Index = 6;
constexpr size_t kEpsilonIndex = 7;
constexpr size_t kWeightDecayIndex = 8;
constexpr size_t kGlobalStepIndex = 9;
constexpr size_t kGradientIndex = 10;
constexpr size_t kUMonadIndex = 11;
constexpr size_t kLambInputNum = 10;
constexpr size_t kLambUMonadInputNum = 11;
constexpr size_t kLambApplyOptimizerAssignOutputNum = 3;
constexpr size_t kLambApplyOptimizerAssignUpdateIndex = 0;

AnfNodePtr CreateNodeBase(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &new_node_inputs,
                          const AnfNodePtr &node) {
  auto new_node = NewCNode(new_node_inputs, graph);
  MS_EXCEPTION_IF_NULL(new_node);

  new_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  new_node->set_scope(node->scope());
  new_node->set_abstract(node->abstract());

  auto types = {common::AnfAlgo::GetOutputInferDataType(node, 0)};
  auto shapes = {common::AnfAlgo::GetOutputInferShape(node, 0)};
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, new_node.get());

  return new_node;
}

AnfNodePtr CreateCastNode(const FuncGraphPtr &graph, const AnfNodePtr &input, const TypeId dst_type) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(input);
  if (common::AnfAlgo::GetOutputInferDataType(input, 0) != dst_type) {
    AnfNodePtr cast = graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kCastOpName)), input});
    common::AnfAlgo::SetOutputTypeAndDetailShape({dst_type}, {common::AnfAlgo::GetOutputDetailShape(input, 0)},
                                                 cast.get());
    common::AnfAlgo::SetNodeAttr(kAttrDstType, MakeValue(static_cast<size_t>(dst_type)), cast);
    cast->set_scope(input->scope());
    return cast;
  }
  return input;
}

AnfNodePtr CreateCastAssignNode(const FuncGraphPtr &graph, const AnfNodePtr &input_node, const TypeId dst_type,
                                const AnfNodePtr &assign_node, bool is_exist_umonad_node,
                                const AnfNodePtr &umonad_node) {
  auto cast_node = CreateCastNode(graph, input_node, dst_type);
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimAssign->name())),
                                             assign_node, cast_node};
  if (is_exist_umonad_node) {
    new_node_inputs.emplace_back(umonad_node);
  }
  return CreateNodeBase(graph, new_node_inputs, cast_node);
}

AnfNodePtr CreateNodeOfBinaryOp(const FuncGraphPtr &graph, const string &op_name, const AnfNodePtr &node1,
                                const AnfNodePtr &node2, const AnfNodePtr &node3) {
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(op_name)), node1, node2};
  return CreateNodeBase(graph, new_node_inputs, node3);
}

ValueNodePtr CreateValueNode(const FuncGraphPtr &graph, double value, const TypeId data_type) {
  auto tensor = std::make_shared<tensor::Tensor>(value, TypeIdToType(data_type));
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  ValueNodePtr value_node = kernel_graph->NewValueNode(tensor->ToAbstract(), tensor);
  kernel_graph->AddValueNodeToGraph(value_node);
  return value_node;
}

AnfNodePtr CreateLambApplyOptimizerAssignNode(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &ori_inputs,
                                              const AnfNodePtr &grad_node, const AnfNodePtr &v_node,
                                              const AnfNodePtr &m_node, const AnfNodePtr &param_node,
                                              const AnfNodePtr &global_step, const AnfNodePtr &sub_beta1,
                                              const AnfNodePtr &sub_beta2, const AnfNodePtr &weight_decay_flag,
                                              const bool is_exist_umonad_node, const AnfNodePtr &update_state_node) {
  std::vector<AnfNodePtr> new_node_inputs = {
    NewValueNode(std::make_shared<Primitive>(prim::kLambApplyOptimizerAssign->name())),
    grad_node,
    v_node,
    m_node,
    param_node,
    ori_inputs[kBeta1Index],
    sub_beta1,
    ori_inputs[kBeta2Index],
    sub_beta2,
    ori_inputs[kEpsilonIndex],
    global_step,
    weight_decay_flag,
    ori_inputs[kWeightDecayIndex]};

  if (is_exist_umonad_node) {
    new_node_inputs.emplace_back(update_state_node);
  }

  auto new_node = NewCNode(new_node_inputs, graph);
  MS_EXCEPTION_IF_NULL(new_node);

  new_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  new_node->set_scope(m_node->scope());

  auto types = {common::AnfAlgo::GetOutputInferDataType(m_node, 0),
                common::AnfAlgo::GetOutputInferDataType(grad_node, 0),
                common::AnfAlgo::GetOutputInferDataType(grad_node, 0)};
  auto shapes = {common::AnfAlgo::GetOutputInferShape(m_node, 0), common::AnfAlgo::GetOutputInferShape(grad_node, 0),
                 common::AnfAlgo::GetOutputInferShape(grad_node, 0)};
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, new_node.get());
  std::vector<AnfNodePtr> lamb_assign_outputs;
  CreateMultipleOutputsOfAnfNode(graph, new_node, kLambApplyOptimizerAssignOutputNum, &lamb_assign_outputs);
  if (lamb_assign_outputs.size() != kLambApplyOptimizerAssignOutputNum) {
    MS_LOG(EXCEPTION) << "The input tensor size[" << lamb_assign_outputs.size()
                      << "] of node [" + new_node->DebugString() + "] is not equal to "
                      << kLambApplyOptimizerAssignOutputNum << trace::DumpSourceLines(new_node);
  }
  return lamb_assign_outputs[kLambApplyOptimizerAssignUpdateIndex];
}

AnfNodePtr CreateLayerNormNode(const FuncGraphPtr &graph, const AnfNodePtr &input_node) {
  // Calc the sum of square
  const std::vector<AnfNodePtr> square_sum_node_inputs = {
    NewValueNode(std::make_shared<Primitive>(prim::kSquareSumV1->name())), input_node};
  auto square_sum_node = NewCNode(square_sum_node_inputs, graph);
  MS_EXCEPTION_IF_NULL(square_sum_node);

  std::vector<int64_t> axis;
  common::AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue(axis), square_sum_node);
  common::AnfAlgo::SetNodeAttr(kAttrKeepDims, MakeValue(false), square_sum_node);
  square_sum_node->set_scope(input_node->scope());
  square_sum_node->set_abstract(input_node->abstract());

  auto types = {common::AnfAlgo::GetOutputInferDataType(input_node, 0)};
  std::vector<size_t> shape = {1};
  common::AnfAlgo::SetOutputInferTypeAndShape(types, {shape}, square_sum_node.get());

  // Calc sqrt of the sum of square
  const std::vector<AnfNodePtr> sqrt_node_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimSqrt->name())),
                                                    square_sum_node};
  auto sqrt_node = NewCNode(sqrt_node_inputs, graph);
  MS_EXCEPTION_IF_NULL(sqrt_node);
  sqrt_node->set_scope(square_sum_node->scope());
  sqrt_node->set_abstract(square_sum_node->abstract());

  common::AnfAlgo::SetOutputInferTypeAndShape(types, {shape}, sqrt_node.get());
  return sqrt_node;
}

AnfNodePtr CreateMakeTupleNode(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &node_inputs) {
  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
  std::vector<TypeId> types;
  std::vector<std::vector<size_t>> shapes;

  for (auto node : node_inputs) {
    make_tuple_inputs.emplace_back(node);
    types.emplace_back(common::AnfAlgo::GetOutputInferDataType(node, 0));
    shapes.emplace_back(common::AnfAlgo::GetOutputInferShape(node, 0));
  }

  auto make_tuple_node = NewCNode(make_tuple_inputs, graph);
  MS_EXCEPTION_IF_NULL(make_tuple_node);

  make_tuple_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, make_tuple_node.get());

  return make_tuple_node;
}

AnfNodePtr CreateUpdateStateNode(const FuncGraphPtr &graph, const bool is_need_update_state,
                                 const AnfNodePtr &umonad_node, const std::vector<AnfNodePtr> &node_list) {
  if (!is_need_update_state) {
    return nullptr;
  }

  AnfNodePtr input_node = nullptr;
  if (node_list.empty()) {
    return nullptr;
  } else if (node_list.size() == 1) {
    input_node = node_list[0];
  } else {
    // For multiple load scenarios, MakeTuple needs to be executed as the input parameter of UpdateState
    input_node = CreateMakeTupleNode(graph, node_list);
  }

  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimUpdateState->name())),
                                             umonad_node, input_node};
  auto update_state_node = NewCNode(new_node_inputs, graph);
  MS_EXCEPTION_IF_NULL(update_state_node);

  update_state_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  update_state_node->set_scope(umonad_node->scope());
  update_state_node->set_abstract(umonad_node->abstract());
  return update_state_node;
}

AnfNodePtr CreateLoadNode(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &ori_inputs, size_t node_index,
                          bool isNeedLoad) {
  if (isNeedLoad) {
    return CreateNodeOfBinaryOp(graph, prim::kPrimLoad->name(), ori_inputs[node_index], ori_inputs[kUMonadIndex],
                                ori_inputs[node_index]);
  } else {
    return ori_inputs[node_index];
  }
}

AnfNodePtr CreateLambApplyWeightAssignNode(const FuncGraphPtr &graph, const AnfNodePtr &w_norm,
                                           const AnfNodePtr &g_norm, const AnfNodePtr &lr, const AnfNodePtr &update,
                                           const AnfNodePtr &param, const bool is_exist_umonad_node,
                                           const AnfNodePtr &update_state_node) {
  std::vector<AnfNodePtr> new_node_inputs = {
    NewValueNode(std::make_shared<Primitive>(prim::kLambApplyWeightAssign->name())), w_norm, g_norm, lr, update, param};

  if (is_exist_umonad_node) {
    new_node_inputs.emplace_back(update_state_node);
  }

  return CreateNodeBase(graph, new_node_inputs, param);
}
}  // namespace

const BaseRef LambFission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimLamb, Xs});
}

const AnfNodePtr LambFission::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto lamb_cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(lamb_cnode);
  auto real_input_num = common::AnfAlgo::GetInputNum(lamb_cnode);
  if (real_input_num < kLambInputNum) {
    MS_LOG(EXCEPTION) << "The input tensor size[" << real_input_num
                      << "] of node [" + lamb_cnode->DebugString() + "] is not equal to " << kLambInputNum
                      << trace::DumpSourceLines(lamb_cnode);
  }

  const auto ori_inputs = lamb_cnode->inputs();
  bool is_exist_umonad_node = ((real_input_num == kLambUMonadInputNum) && HasAbstractUMonad(ori_inputs[kUMonadIndex]));
  AnfNodePtr param_node = CreateLoadNode(graph, ori_inputs, kParamIndex, is_exist_umonad_node);
  AnfNodePtr v_node = CreateLoadNode(graph, ori_inputs, kVIndex, is_exist_umonad_node);
  AnfNodePtr m_node = CreateLoadNode(graph, ori_inputs, kMIndex, is_exist_umonad_node);
  AnfNodePtr global_step_node = CreateLoadNode(graph, ori_inputs, kGlobalStepIndex, is_exist_umonad_node);

  std::vector<AnfNodePtr> load_inputs = {param_node, v_node, m_node, global_step_node};
  AnfNodePtr umonad_node1 = CreateUpdateStateNode(graph, is_exist_umonad_node, ori_inputs[kUMonadIndex], load_inputs);

  // cast param to float32
  auto param_fp32 = CreateCastNode(graph, param_node, kNumberTypeFloat32);
  // cast grad to float32
  auto gradient_fp32 = CreateCastNode(graph, ori_inputs[kGradientIndex], kNumberTypeFloat32);
  // cast global stpe to float32
  auto new_global_step = CreateCastNode(graph, global_step_node, kNumberTypeFloat32);
  // cast m to float32
  auto m_fp32 = CreateCastNode(graph, m_node, kNumberTypeFloat32);
  // cast v to float32
  auto v_fp32 = CreateCastNode(graph, v_node, kNumberTypeFloat32);

  // create weight decay flag, the default is true. Controlled by the value of weight decay.
  // The value of weight decay will be zero, when flag is false.
  auto weight_decay_flag = CreateValueNode(graph, 1.0, kNumberTypeFloat32);

  auto num_one = CreateValueNode(graph, 1.0, kNumberTypeFloat32);
  // create 1-beta1
  auto sub_beta1 = CreateNodeOfBinaryOp(graph, kSubOpName, num_one, ori_inputs[kBeta1Index], ori_inputs[kBeta1Index]);
  // create 1-beta2
  auto sub_beta2 = CreateNodeOfBinaryOp(graph, kSubOpName, num_one, ori_inputs[kBeta2Index], ori_inputs[kBeta2Index]);

  auto update =
    CreateLambApplyOptimizerAssignNode(graph, ori_inputs, gradient_fp32, v_fp32, m_fp32, param_fp32, new_global_step,
                                       sub_beta1, sub_beta2, weight_decay_flag, is_exist_umonad_node, umonad_node1);
  auto umonad_node2 = CreateUpdateStateNode(graph, is_exist_umonad_node, umonad_node1, {update});

  // create w_norm = op_norm(param_fp32)
  auto w_norm = CreateLayerNormNode(graph, param_fp32);
  // create g_norm = op_norm(update)
  auto g_norm = CreateLayerNormNode(graph, update);

  TypeId data_type = common::AnfAlgo::GetOutputInferDataType(ori_inputs[kParamIndex], 0);
  auto cast_assign_v_node =
    CreateCastAssignNode(graph, v_fp32, data_type, ori_inputs[kVIndex], is_exist_umonad_node, umonad_node2);
  auto cast_assign_m_node =
    CreateCastAssignNode(graph, m_fp32, data_type, ori_inputs[kMIndex], is_exist_umonad_node, umonad_node2);
  AnfNodePtr umonad_node3 =
    CreateUpdateStateNode(graph, is_exist_umonad_node, umonad_node2, {cast_assign_v_node, cast_assign_m_node});

  auto lamb_node = CreateLambApplyWeightAssignNode(graph, w_norm, g_norm, ori_inputs[kLearningRateIndex], update,
                                                   param_fp32, is_exist_umonad_node, umonad_node3);
  auto umonad_node4 = CreateUpdateStateNode(graph, is_exist_umonad_node, umonad_node3, {lamb_node});

  auto cast_assign_param_node =
    CreateCastAssignNode(graph, param_fp32, data_type, ori_inputs[kParamIndex], is_exist_umonad_node, umonad_node4);
  auto umonad_node5 = CreateUpdateStateNode(graph, is_exist_umonad_node, umonad_node4, {cast_assign_param_node});

  if (is_exist_umonad_node) {
    auto depend_node = CreateNodeOfBinaryOp(graph, prim::kPrimDepend->name(), cast_assign_param_node, umonad_node5,
                                            cast_assign_param_node);
    return depend_node;
  }
  return cast_assign_param_node;
}
}  // namespace opt
}  // namespace mindspore
